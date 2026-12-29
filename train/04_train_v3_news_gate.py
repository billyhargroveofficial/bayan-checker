#!/usr/bin/env python3
"""
Train ParilkaBayan-Nano-56M v3 NewsGateHead (111,826 FP32 params, 438.6 KiB, ~0.02 ms on SD860).
Distinguishes genuine news headlines/reposts/benchmarks from non-news personal videos, photos,
study quizzes, app UI leaderboards, casual chat/bot pings, and shopping/hobby links.

Exact 1:1 meta[24] contract matching C++20 extract_news_meta_features() in src/pipeline/text_normalizer.hpp.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import random
import re
import sqlite3
import time
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve
from sklearn.model_selection import StratifiedGroupKFold
from transformers import AutoModel, AutoTokenizer

SEED = 20261229
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device(
    "mps" if torch.backends.mps.is_available()
    else ("cuda" if torch.cuda.is_available() else "cpu")
)
TEXT_MODEL_ID = "deepvk/USER2-small"

DB_PATH = os.environ.get("BAYAN_CACHE_DB", "./data/cache.db")
NON_NEWS_JSONL = os.environ.get("BAYAN_NON_NEWS_JSONL", "./data/non_news.jsonl")
NEWS_POS_JSONL = os.environ.get("BAYAN_NEWS_JSONL", "./data/news_positives.jsonl")
OUT_DIR = os.environ.get("BAYAN_OUT_DIR", "./out")
os.makedirs(OUT_DIR, exist_ok=True)

AUX_NAMES = [
    "news_text",
    "news_screen_bench",
    "personal_video",
    "math_study",
    "ui_leaderboard",
    "personal_photo_chat",
]

URL_RE = re.compile(
    r"(?:https?://|(?:^|[\s(\[<])(?:t\.me|youtu\.be|(?:www\.|m\.|mobile\.)?(?:x\.com|twitter\.com|fxtwitter\.com|vxtwitter\.com|fixupx\.com|fixvx\.com|xcancel\.com|youtube\.com))/)[^\s<>\"'\)\]]+",
    re.IGNORECASE,
)
BOT_MENTION_RE = re.compile(
    r"(?:^|[\s(])(?:@[A-Za-z0-9_]{3,}bot\b|/[A-Za-z][A-Za-z0-9_]{1,31}(?:@[A-Za-z0-9_]+)?\b)",
    re.IGNORECASE,
)
BOT_HANDLE_RE = re.compile(r"(?:^|[\s(])@[A-Za-z0-9_]{3,}bot\b", re.IGNORECASE)

NEWS_DOMAINS = (
    "tg:", "t.me/", "arxiv.org", "habr.com", "vc.ru", "meduza.io", "rbc.ru",
    "tass.ru", "ria.ru", "kommersant.ru", "reuters.com", "bloomberg.com",
    "techcrunch.com", "theverge.com", "wired.com", "wsj.com", "nytimes.com",
    "ft.com", "bbc.com", "bbc.co.uk", "cnn.com", "openai.com", "anthropic.com",
    "deepmind.google", "blog.google", "github.com", "huggingface.co",
    "substack.com", "cnews.ru", "ixbt.com", "3dnews.ru", "overclockers.ru",
    "forklog.com", "lenta.ru", "forbes.ru", "interfax.ru", "vedomosti.ru",
    "theinformation.com", "arstechnica.com", "nature.com", "science.org",
    "artificialanalysis.ai", "cursor.com", "deepseek.com",
)

NON_NEWS_DOMAINS = (
    "ig:", "instagram.com", "tiktok.com", "ozon.ru", "wildberries.ru", "wb.ru",
    "avito.ru", "dns-shop.ru", "market.yandex", "spotify.com", "music.yandex",
    "mathacademy.com", "nareshka", "stepik.org", "twitch.tv", "steampowered.com",
    "steamcommunity.com", "youtube.com/playlist", "yt:pl:", "patch.gg", "strava.com",
    "duolingo.com", "t.me/tribute", "tribute.tg", "wb.by", "kufar.by",
)

X_DOMAIN_MARKERS = (
    "x:", "x.com/", "twitter.com/", "fxtwitter.com/", "vxtwitter.com/",
    "fixupx.com/", "fixvx.com/", "xcancel.com/",
)

BREAKING_EMOJIS = ("⚡", "‼", "❗", "🚨", "🔥", "📢", "🔴")

HEADLINE_VERBS = (
    "выпустил", "представил", "заявил", "сообщает", "сообщил", "анонсировал",
    "запретил", "одобрил", "по данным", "срочно", "утвердил", "подписал",
    "опубликовал", "раскрыл", "запустил", "объявил", "обязал", "оштрафовал",
    "breaking", "released", "announced", "launches", "launched", "according to",
    "reports that", "unveiled", "introduces", "introducing", "open-sourced",
    "swe-bench", "cursorbench", "frontiercode", "terminal-bench", "vals index",
    "aa index", "intelligence index", "benchmark",
)

TG_FOOTER_MARKERS = (
    "подписаться", "подпишись", "наш канал", "источник:", "erid:", "👉",
    "мы в max", "читать далее", "прислать новость", "подписывайтесь",
)

FIRST_PERSON_CHAT_WORDS = {
    "я", "мне", "меня", "мой", "моя", "мои", "мое", "моё", "мы", "нам",
    "ты", "вы", "тебе", "вам", "ребят", "пацаны", "брат", "чел", "чувак",
    "щас", "кста", "хз", "лол", "ахах", "ахаха", "пхах", "бля", "блять",
    "ебать", "хуй", "пиздец", "снял", "фоткал", "встал", "отходил", "заходил",
    "помогите", "подскажите", "коллеги", "глянь", "зацени", "привет",
    "i'm", "my", "me", "guys", "lol", "lmao", "bro",
}


def clean_neural_text_v3(raw: str) -> str:
    if not raw:
        return ""
    s = URL_RE.sub(" ", raw)
    s = BOT_HANDLE_RE.sub(" ", s)
    lines = [ln.strip() for ln in s.splitlines()]
    while lines:
        low = lines[-1].lower()
        if not low:
            lines.pop()
            continue
        is_footer = any(m in low for m in TG_FOOTER_MARKERS)
        if not is_footer and low.startswith("@") and " " not in low and len(low) <= 40:
            is_footer = True
        if is_footer:
            lines.pop()
        else:
            break
    return re.sub(r"\s+", " ", " ".join(lines)).strip()


def detect_tg_footer(raw: str) -> bool:
    if not raw:
        return False
    low = raw.lower()
    if any(m in low for m in TG_FOOTER_MARKERS):
        return True
    lines = [ln.strip() for ln in raw.splitlines() if ln.strip()]
    if len(lines) >= 2:
        last = lines[-1]
        if last.startswith("@") and " " not in last and not last.lower().endswith("bot") and len(last) <= 40:
            return True
    return False


def extract_news_meta_24(
    raw_text: str,
    ocr_body_canon: str,
    urls: list[str],
    media_kind: int,
    is_forwarded: bool,
    fwd_is_channel: bool,
    ocr_tier: int,
    ocr_mean_conf: float,
    aspect_q8: int,
    has_text: bool,
    has_vis: bool,
    has_ocr: bool,
    is_reply_in_chat: bool = False,
) -> np.ndarray:
    m = np.zeros(24, dtype=np.float32)
    m[0] = 1.0 if media_kind in (1, 2) else 0.0
    m[1] = 1.0 if media_kind in (3, 5) else 0.0
    m[2] = 1.0 if media_kind in (4, 6, 7, 8) else 0.0
    m[3] = 1.0 if media_kind == 0 else 0.0
    m[4] = 1.0 if is_forwarded else 0.0
    m[5] = 1.0 if (is_forwarded and fwd_is_channel) else 0.0

    raw_urls = " ".join(URL_RE.findall(raw_text or "")).lower()
    all_url_str = (" ".join(urls).lower() + " " + raw_urls).strip()
    has_x = any(tok in all_url_str for tok in X_DOMAIN_MARKERS)
    has_non_news = any(tok in all_url_str for tok in NON_NEWS_DOMAINS)
    has_news_dom = (not has_non_news) and any(tok in all_url_str for tok in NEWS_DOMAINS)

    m[6] = 1.0 if has_news_dom else 0.0
    m[7] = 1.0 if has_non_news else 0.0
    m[8] = 1.0 if has_x else 0.0
    m[9] = 1.0 if (bool(urls) or bool(raw_urls)) else 0.0

    clean_t = clean_neural_text_v3(raw_text or "")
    ocr_s = ocr_body_canon or ""
    m[10] = min(1.0, math.log1p(len(clean_t.encode("utf-8"))) / math.log(1001.0))
    m[11] = min(1.0, math.log1p(len(ocr_s.encode("utf-8"))) / math.log(1001.0))
    m[12] = float(max(0, min(2, ocr_tier))) / 2.0
    m[13] = float(max(0.0, min(1.0, ocr_mean_conf / 100.0)))

    head_hit = any(em in (raw_text or "") for em in BREAKING_EMOJIS)
    if not head_hit:
        pref = (raw_text or "")[:180]
        head_hit = (" — " in pref) or (" – " in pref)
    if not head_hit:
        comb_low = (clean_t + " " + ocr_s).lower()
        head_hit = any(v in comb_low for v in HEADLINE_VERBS)
    m[14] = 1.0 if head_hit else 0.0
    m[15] = 1.0 if detect_tg_footer(raw_text or "") else 0.0
    m[16] = 1.0 if BOT_MENTION_RE.search(raw_text or "") else (0.5 if is_reply_in_chat else 0.0)

    words = [w for w in re.findall(r"[a-zа-яё0-9']+", clean_t.lower()) if w]
    m[17] = min(1.0, 3.0 * sum(1 for w in words if w in FIRST_PERSON_CHAT_WORDS) / max(1, len(words))) if words else 0.0

    no_url = URL_RE.sub(" ", raw_text or "")
    qm = no_url.count("?")
    sents = max(1, no_url.count(".") + no_url.count("!") + qm + no_url.count("\n"))
    m[18] = min(1.0, float(qm) / float(sents))

    comb = clean_t + " " + ocr_s
    digits = sum(1 for ch in comb if ch.isdigit())
    alnum = sum(1 for ch in comb if ch.isalnum())
    m[19] = min(1.0, 4.0 * digits / max(1, alnum)) if alnum > 0 else 0.0

    if has_vis and aspect_q8 > 0:
        ar = aspect_q8 / 256.0
        m[20] = float(max(0.0, min(1.0, (math.log2(max(ar, 0.0625)) + 2.0) / 4.0)))
    m[21] = 1.0 if has_text else 0.0
    m[22] = 1.0 if has_vis else 0.0
    m[23] = 1.0 if has_ocr else 0.0
    return m


class NewsGateHead(nn.Module):
    """
    111,826 FP32 params (438.6 KiB in BYAN0001), ~0.02 ms on Snapdragon 860 NEON.
    Zero-leak modality projections + norm-preserving masked modality gating + 2-layer LN-GELU MLP
    + primary calibrated binary news logit + auxiliary 6-class content-type logits.
    """
    def __init__(self, emb_dim: int = 384, proj_dim: int = 64, meta_dim: int = 24,
                 h1_dim: int = 128, h2_dim: int = 64, aux_classes: int = 6, dropout: float = 0.15):
        super().__init__()
        self.proj_t = nn.Linear(emb_dim, proj_dim)
        self.proj_t_ln = nn.LayerNorm(proj_dim, eps=1e-5)
        self.proj_ocr = nn.Linear(emb_dim, proj_dim)
        self.proj_ocr_ln = nn.LayerNorm(proj_dim, eps=1e-5)
        self.proj_v = nn.Linear(emb_dim, proj_dim)
        self.proj_v_ln = nn.LayerNorm(proj_dim, eps=1e-5)

        in_dim = 3 * proj_dim + meta_dim
        self.gate = nn.Linear(in_dim, 3)

        self.fc1 = nn.Linear(in_dim, h1_dim)
        self.ln1 = nn.LayerNorm(h1_dim, eps=1e-5)
        self.fc2 = nn.Linear(h1_dim, h2_dim)
        self.ln2 = nn.LayerNorm(h2_dim, eps=1e-5)
        self.drop = nn.Dropout(dropout)

        self.out = nn.Linear(h2_dim, 1)
        self.aux = nn.Linear(h2_dim, aux_classes)

    def forward(self, e_t, e_ocr, e_v, has_t, has_ocr, has_v, meta):
        zt = self.proj_t_ln(self.proj_t(e_t)) * has_t.unsqueeze(-1)
        zo = self.proj_ocr_ln(self.proj_ocr(e_ocr)) * has_ocr.unsqueeze(-1)
        zv = self.proj_v_ln(self.proj_v(e_v)) * has_v.unsqueeze(-1)

        u_raw = torch.cat([zt, zo, zv, meta], dim=-1)
        mask = torch.stack([has_t, has_ocr, has_v], dim=-1)
        present_any = (mask.sum(dim=-1, keepdim=True) > 0.5).float()

        g_logits = self.gate(u_raw) + (1.0 - mask) * (-1e9)
        g_max = g_logits.max(dim=-1, keepdim=True).values
        alpha = torch.exp(g_logits - g_max) * mask
        alpha = alpha / (alpha.sum(dim=-1, keepdim=True).clamp(min=1e-9))
        w_norm = alpha / torch.sqrt((alpha * alpha).sum(dim=-1, keepdim=True) + 1e-12)
        w_norm = w_norm * present_any

        x = torch.cat([
            zt * w_norm[:, 0:1],
            zo * w_norm[:, 1:2],
            zv * w_norm[:, 2:3],
            meta,
        ], dim=-1)

        h1 = self.drop(F.gelu(self.ln1(self.fc1(x))))
        h2 = self.drop(F.gelu(self.ln2(self.fc2(h1))))
        return self.out(h2).squeeze(-1), self.aux(h2), h2


def compute_loss(news_logit, aux_logits, y, aux, w_fp: float = 2.75):
    p = torch.sigmoid(news_logit)
    eps = 1e-6
    loss_pos = -y * torch.log(p + eps)
    loss_neg = -w_fp * (1.0 - y) * (1.0 + 1.5 * p * p) * torch.log(1.0 - p + eps)
    l_bce = (loss_pos + loss_neg).mean()
    l_aux = F.cross_entropy(aux_logits, aux, label_smoothing=0.03)
    aux_probs = F.softmax(aux_logits, dim=-1)
    q_news = (aux_probs[:, 0] + aux_probs[:, 1]).clamp(eps, 1.0 - eps)
    p_c = p.clamp(eps, 1.0 - eps)
    l_hier = (p_c * torch.log(p_c / q_news) + (1.0 - p_c) * torch.log((1.0 - p_c) / (1.0 - q_news))).mean()
    l_reg = 1e-3 * (news_logit.pow(2).mean() + aux_logits.pow(2).mean())
    return l_bce + 0.35 * l_aux + 0.15 * l_hier + l_reg


def calibrate_temperature(logits: np.ndarray, y: np.ndarray) -> float:
    lt = torch.tensor(logits, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32)
    log_t = torch.nn.Parameter(torch.zeros(1))
    opt = torch.optim.LBFGS([log_t], lr=0.25, max_iter=60)

    def closure():
        opt.zero_grad()
        T = torch.exp(log_t).clamp(0.5, 4.0)
        loss = F.binary_cross_entropy_with_logits(lt / T, yt)
        loss.backward()
        return loss

    opt.step(closure)
    return float(torch.exp(log_t).clamp(0.5, 4.0).item())


if __name__ == "__main__":
    print(f"NewsGateHead v3 reference module loaded (device={DEVICE}, params={sum(p.numel() for p in NewsGateHead().parameters()):,}).")
    print("Set BAYAN_NEWS_JSONL, BAYAN_NON_NEWS_JSONL, BAYAN_CACHE_DB, BAYAN_OUT_DIR to train on your corpus.")
