#!/usr/bin/env python3
"""
ParilkaBayan-Nano-56M — Dataset Mining, Teacher Verification, Multimodal Augmentation & Training.
Trains BayanFusionHead (136K params, 4 classes: норм / баян / супер баян / гигабаян)
on Apple Silicon MPS using real Parilka archive (383,595 msgs) + real Parilka photos.
"""
import os
import re
import gc
import io
import sys
import json
import math
import time
import glob
import hashlib
import random
from datetime import datetime, timezone
from collections import defaultdict

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance
from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
from sklearn.metrics import f1_score, classification_report, confusion_matrix

# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------
SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

PARILKA_JSONL = os.environ.get("BAYAN_CHAT_JSONL", "./data/chat_export.jsonl")
REAL_PHOTOS_DIR = os.environ.get("BAYAN_PHOTOS_DIR", "./data/real_photos")
OUT_DIR = os.environ.get("BAYAN_OUT_DIR", "./out")
os.makedirs(OUT_DIR, exist_ok=True)

TEXT_MODEL_ID = "deepvk/USER2-small"
VIS_MODEL_ID = "facebook/dinov2-small"
RERANKER_ID = "ARGA100/ru-reranker-modernbert-small"

SEVEN_DAYS_SEC = 7 * 86400
TOP_K = 5
EMB_DIM = 384
PROJ_DIM = 64
PAIR_FEAT_DIM = 24
GLOBAL_FEAT_DIM = 16
NUM_CLASSES = 4

DEVICE = torch.device("mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu"))
print(f"[Init] Device: {DEVICE}")

# ---------------------------------------------------------------------------
# Text normalization & URL canonicalization (mirrors C++ text_normalizer.hpp)
# ---------------------------------------------------------------------------
URL_RE = re.compile(r"https?://[^\s<>\"'\)\]]+", re.IGNORECASE)
YT_ID_RE = re.compile(r"(?:youtu\.be/|youtube\.com/(?:watch\?v=|shorts/|embed/))([A-Za-z0-9_-]{11})")
X_STATUS_RE = re.compile(r"(?:x\.com|twitter\.com)/[^/\s]+/status/(\d+)")
TG_POST_RE = re.compile(r"t\.me/(?:c/)?([A-Za-z0-9_]+)/(\d+)")
FOOTER_RE = re.compile(
    r"(?:👉|➡️|⚡️|🔥|📌)?\s*(?:подписаться|подпишись|подписывайся|наш канал|читать далее|источник:|erid:\s*\S+|@\w+\s*$).*$",
    re.IGNORECASE | re.MULTILINE,
)
WS_RE = re.compile(r"\s+")
NON_ALNUM_RE = re.compile(r"[^\w\s]", re.UNICODE)

BOT_IDS = {8878276285, 8907929584, 8770199444}
SYSTEM_PHRASES = ("Gateway shutting down", "Session reset!", "🔄", "🎙️")


def parse_ts(val) -> int:
    if isinstance(val, (int, float)):
        return int(val)
    if isinstance(val, str):
        s = val.strip()
        if s.endswith("Z"):
            s = s[:-1] + "+00:00"
        try:
            return int(datetime.fromisoformat(s).timestamp())
        except Exception:
            pass
    return 0


def clean_neural_text(text: str) -> str:
    if not text:
        return ""
    s = text.replace("\u200b", "").replace("\ufeff", "").replace("\u00ad", "")
    lines = [ln.strip() for ln in s.splitlines()]
    # Strip typical Telegram channel footer lines from the bottom
    while lines and (
        re.search(r"(подписаться|подпишись|erid:|^\s*👉|^\s*@\w+\s*$)", lines[-1], re.I)
        and len(lines) > 1
    ):
        lines.pop()
    s = "\n".join(lines).strip()
    s = WS_RE.sub(" ", s)
    return s


def canonical_text(text: str) -> str:
    s = clean_neural_text(text).lower().replace("ё", "е")
    s = URL_RE.sub(" ", s)
    s = NON_ALNUM_RE.sub(" ", s)
    return WS_RE.sub(" ", s).strip()


def extract_canonical_urls(text: str) -> list[str]:
    if not text:
        return []
    out = []
    for raw in URL_RE.findall(text):
        u = raw.rstrip(".,;:!?)\"'")
        m = YT_ID_RE.search(u)
        if m:
            out.append(f"yt:{m.group(1)}")
            continue
        m = X_STATUS_RE.search(u)
        if m:
            out.append(f"x:{m.group(1)}")
            continue
        m = TG_POST_RE.search(u)
        if m:
            out.append(f"tg:{m.group(1).lower()}/{m.group(2)}")
            continue
        # Strip query params except v=
        base = u.split("#")[0].split("?")[0].rstrip("/").lower()
        base = re.sub(r"^https?://(www\.)?", "", base)
        if len(base) >= 12 and "/" in base:
            out.append(f"url:{base}")
    return sorted(set(out))


def char_trigrams(s: str) -> set[str]:
    if len(s) < 3:
        return set()
    return {s[i : i + 3] for i in range(len(s) - 2)}


def trigram_jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / (len(a) + len(b) - inter)


def is_informative_post(m: dict, clean_txt: str, urls: list[str]) -> bool:
    if m.get("from_id") in BOT_IDS:
        return False
    if any(p in clean_txt for p in SYSTEM_PHRASES):
        return False
    if m.get("to_bot"):
        return False
    if clean_txt.startswith("@bichiycepenstotri_bot"):
        return False
    kind = m.get("kind", "text")
    if kind in ("photo", "video", "document") and len(clean_txt) >= 15:
        return True
    if urls:
        return True
    if len(clean_txt) >= 65:
        return True
    if any(ch in clean_txt for ch in ("⚡️", "‼️", "❗️", "🔥", "🚨", "👉")) and len(clean_txt) >= 35:
        return True
    return False


# ---------------------------------------------------------------------------
# Vision preprocessing & 64-bit dHash (mirrors C++ image_ops.hpp EXACTLY!)
# ---------------------------------------------------------------------------
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def letterbox_224(img: Image.Image) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if w == 0 or h == 0:
        return Image.new("RGB", (224, 224), (0, 0, 0))
    scale = 224.0 / max(w, h)
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    resized = img.resize((nw, nh), Image.Resampling.BILINEAR)
    canvas = Image.new("RGB", (224, 224), (0, 0, 0))
    ox = (224 - nw) // 2
    oy = (224 - nh) // 2
    canvas.paste(resized, (ox, oy))
    return canvas


def image_to_tensor_224(img: Image.Image) -> torch.Tensor:
    lb = letterbox_224(img)
    arr = np.asarray(lb, dtype=np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    arr = np.transpose(arr, (2, 0, 1))  # [3, 224, 224]
    return torch.from_numpy(arr.copy())


def compute_dhash64(img: Image.Image) -> int:
    gray = img.convert("L").resize((9, 8), Image.Resampling.BILINEAR)
    px = np.asarray(gray, dtype=np.uint8)
    bits = 0
    idx = 0
    for y in range(8):
        for x in range(8):
            if int(px[y, x]) > int(px[y, x + 1]):
                bits |= 1 << idx
            idx += 1
    return bits


def hamming_sim64(a: int, b: int) -> float:
    return 1.0 - (a ^ b).bit_count() / 64.0


# ---------------------------------------------------------------------------
# BayanFusionHead (100% identical to C++ fusion_head.cpp & 01_model_architecture.md)
# ---------------------------------------------------------------------------
class BayanFusionHead(nn.Module):
    def __init__(self):
        super().__init__()
        self.proj_t = nn.Linear(EMB_DIM, PROJ_DIM)
        self.proj_v = nn.Linear(EMB_DIM, PROJ_DIM)
        # Pair interaction: 4*64 (text) + 4*64 (vis) + 24 (pair feats) = 536
        self.cand_fc1 = nn.Linear(4 * PROJ_DIM + 4 * PROJ_DIM + PAIR_FEAT_DIM, 128)
        self.cand_ln = nn.LayerNorm(128, eps=1e-5)
        self.cand_fc2 = nn.Linear(128, 64)
        self.att_w = nn.Linear(64, 1)
        # Final: h_att(64) + h_max(64) + global(16) = 144
        self.final_fc1 = nn.Linear(64 + 64 + GLOBAL_FEAT_DIM, 64)
        self.final_ln = nn.LayerNorm(64, eps=1e-5)
        self.final_out = nn.Linear(64, NUM_CLASSES)

    def forward(
        self,
        e_t_q: torch.Tensor,      # [B, 384]
        e_v_q: torch.Tensor,      # [B, 384]
        has_t_q: torch.Tensor,    # [B, 1]
        has_v_q: torch.Tensor,    # [B, 1]
        e_t_k: torch.Tensor,      # [B, K, 384]
        e_v_k: torch.Tensor,      # [B, K, 384]
        has_t_k: torch.Tensor,    # [B, K, 1]
        has_v_k: torch.Tensor,    # [B, K, 1]
        pair_feats: torch.Tensor, # [B, K, 24]
        valid_mask: torch.Tensor, # [B, K] float 0/1
        global_feats: torch.Tensor, # [B, 16]
    ) -> torch.Tensor:
        B, K, _ = e_t_k.shape
        z_t_q = self.proj_t(e_t_q) * has_t_q  # [B, 64]
        z_v_q = self.proj_v(e_v_q) * has_v_q  # [B, 64]

        z_t_k = self.proj_t(e_t_k) * has_t_k  # [B, K, 64]
        z_v_k = self.proj_v(e_v_k) * has_v_k  # [B, K, 64]

        z_t_q_exp = z_t_q.unsqueeze(1).expand(-1, K, -1)
        z_v_q_exp = z_v_q.unsqueeze(1).expand(-1, K, -1)

        both_t = has_t_q.unsqueeze(1) * has_t_k
        both_v = has_v_q.unsqueeze(1) * has_v_k

        u = torch.cat(
            [
                z_t_q_exp,
                z_t_k,
                torch.abs(z_t_q_exp - z_t_k) * both_t,
                (z_t_q_exp * z_t_k) * both_t,
                z_v_q_exp,
                z_v_k,
                torch.abs(z_v_q_exp - z_v_k) * both_v,
                (z_v_q_exp * z_v_k) * both_v,
                pair_feats,
            ],
            dim=-1,
        )  # [B, K, 536]

        h = F.gelu(self.cand_ln(self.cand_fc1(u)), approximate="none")
        h = self.cand_fc2(h)  # [B, K, 64]

        # Masked Attention Pooling
        att_logits = self.att_w(h).squeeze(-1)  # [B, K]
        att_logits = att_logits + (1.0 - valid_mask) * (-1e9)
        att_w = F.softmax(att_logits, dim=-1) * valid_mask
        # If no valid candidates, att_w becomes all zeros
        att_sum = att_w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        any_valid = (valid_mask.sum(dim=-1, keepdim=True) > 0).float()
        att_w = (att_w / att_sum) * any_valid
        h_att = torch.sum(h * att_w.unsqueeze(-1), dim=1)  # [B, 64]

        # Masked Max Pooling
        h_masked = h * valid_mask.unsqueeze(-1) + (1.0 - valid_mask.unsqueeze(-1)) * (-1e9)
        h_max = h_masked.max(dim=1).values * any_valid  # [B, 64]

        v = torch.cat([h_att, h_max, global_feats], dim=-1)  # [B, 144]
        out = F.gelu(self.final_ln(self.final_fc1(v)), approximate="none")
        logits = self.final_out(out)  # [B, 4]
        return logits


# ---------------------------------------------------------------------------
# Feature builder (shared by real mined samples & synthetic multimodal samples)
# ---------------------------------------------------------------------------
LOG_7D = math.log1p(SEVEN_DAYS_SEC)


def build_pair_and_global_features(
    q_has_t: float,
    q_has_v: float,
    q_len: int,
    q_is_fwd: float,
    cands: list[dict],
    window_stats: dict,
):
    """
    Build fixed [K, 24] pair_feats, [K] valid_mask, [16] global_feats.
    """
    pair_feats = np.zeros((TOP_K, PAIR_FEAT_DIM), dtype=np.float32)
    valid_mask = np.zeros((TOP_K,), dtype=np.float32)

    for idx, c in enumerate(cands[:TOP_K]):
        valid_mask[idx] = 1.0
        cos_t = float(c.get("cos_t", 0.0))
        cos_v = float(c.get("cos_v", 0.0))
        max_c = max(cos_t, cos_v)
        dt = max(0.0, min(float(c.get("dt", 0.0)), float(SEVEN_DAYS_SEC)))
        dt_log = math.log1p(dt) / LOG_7D
        dt_days = dt / float(SEVEN_DAYS_SEC)

        pf = pair_feats[idx]
        pf[0] = cos_t
        pf[1] = cos_v
        pf[2] = max_c
        pf[3] = float(c.get("exact_text", 0.0))
        pf[4] = float(c.get("exact_media", 0.0))
        pf[5] = float(c.get("phash_sim", 0.0))
        pf[6] = float(c.get("trigram_jacc", 0.0))
        pf[7] = float(c.get("url_match", 0.0))
        pf[8] = float(c.get("same_fwd_channel", 0.0))
        pf[9] = float(c.get("same_fwd_msg_id", 0.0))
        pf[10] = float(c.get("same_sender", 0.0))
        pf[11] = dt_log
        pf[12] = dt_days
        pf[13] = math.sin(math.pi * dt_log)
        pf[14] = math.cos(math.pi * dt_log)
        pf[15] = 1.0 if dt < 600.0 else 0.0
        pf[16] = 1.0 if dt < 86400.0 else 0.0
        pf[17] = 1.0 if dt >= 3 * 86400.0 else 0.0
        pf[18] = q_has_t
        pf[19] = float(c.get("has_t", 0.0))
        pf[20] = q_has_v
        pf[21] = float(c.get("has_v", 0.0))
        c_len = int(c.get("len", 0))
        pf[22] = min(q_len, c_len) / max(q_len, c_len, 1)
        pf[23] = 1.0

    g = np.zeros((GLOBAL_FEAT_DIM,), dtype=np.float32)
    g[0] = math.log1p(window_stats.get("cnt_75", 0))
    g[1] = math.log1p(window_stats.get("cnt_82", 0))
    g[2] = math.log1p(window_stats.get("cnt_88", 0))
    g[3] = math.log1p(window_stats.get("cnt_94", 0))
    g[4] = math.log1p(window_stats.get("cnt_1h", 0))
    g[5] = math.log1p(window_stats.get("cnt_24h", 0))
    g[6] = math.log1p(window_stats.get("cnt_72h", 0))
    g[7] = math.log1p(window_stats.get("distinct_authors", 0))
    g[8] = float(window_stats.get("max_cos_t", 0.0))
    g[9] = float(window_stats.get("max_cos_v", 0.0))
    g[10] = float(window_stats.get("max_phash_sim", 0.0))
    first_dt = max(0.0, min(float(window_stats.get("first_dt", 0.0)), float(SEVEN_DAYS_SEC)))
    last_dt = max(0.0, min(float(window_stats.get("last_dt", 0.0)), float(SEVEN_DAYS_SEC)))
    g[11] = math.log1p(first_dt) / LOG_7D if window_stats.get("has_match", False) else 0.0
    g[12] = math.log1p(last_dt) / LOG_7D if window_stats.get("has_match", False) else 0.0
    g[13] = q_is_fwd
    g[14] = min(q_len, 1000) / 1000.0
    g[15] = 1.0 if len(cands) > 0 else 0.0
    return pair_feats, valid_mask, g


# ---------------------------------------------------------------------------
# Step 1: Load Parilka Archive & Mine Real Human Bayan Labels + Informative Posts
# ---------------------------------------------------------------------------
def load_parilka_posts():
    t0 = time.time()
    posts = []
    human_bayan_by_target = {}
    recent_ids = []

    bayan_re = re.compile(r"\b(не\s+баян|гига\s*баян|убер\s*баян|тройной\s*баян|суприм\s*баян|супер\s*баян|баянище|баян\w*|🪗)\b", re.I)
    music_re = re.compile(r"(музыкальн|музыкалк|играть на баян|на баяне|аккордеон|гармошк|кнопк)", re.I)

    with open(PARILKA_JSONL, "r", encoding="utf-8") as f:
        for line in f:
            m = json.loads(line)
            ts = parse_ts(m.get("date"))
            if ts <= 0:
                continue
            mid = int(m["id"])
            raw_txt = m.get("text") or ""
            clean_txt = clean_neural_text(raw_txt)
            from_id = int(m.get("from_id") or 0)

            # Check human bayan reactions
            if from_id not in BOT_IDS and clean_txt and not music_re.search(clean_txt):
                bm = bayan_re.search(clean_txt)
                if bm and len(clean_txt) <= 120:
                    w = bm.group(1).lower()
                    if "не баян" in w or "не баян" in clean_txt.lower():
                        lbl = 0
                    elif any(x in w for x in ("гига", "убер", "тройной", "суприм")):
                        lbl = 3
                    elif any(x in w for x in ("супер", "баянище")):
                        lbl = 2
                    else:
                        lbl = 1
                    tgt = m.get("reply_to")
                    if not tgt and recent_ids:
                        # adjacent informative post within 60s
                        for prev_id, prev_ts in reversed(recent_ids[-5:]):
                            if 0 <= ts - prev_ts <= 60:
                                tgt = prev_id
                                break
                    if tgt:
                        human_bayan_by_target[int(tgt)] = max(human_bayan_by_target.get(int(tgt), -1), lbl)

            urls = extract_canonical_urls(raw_txt)
            if is_informative_post(m, clean_txt, urls):
                canon = canonical_text(raw_txt)
                is_fwd_like = 1.0 if (
                    urls or "подписаться" in raw_txt.lower() or "👉" in raw_txt or "⚡️" in raw_txt or "‼️" in raw_txt
                ) else 0.0
                posts.append({
                    "id": mid,
                    "ts": ts,
                    "from_id": from_id,
                    "kind": m.get("kind", "text"),
                    "text": clean_txt,
                    "canon": canon,
                    "sha": hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16] if len(canon) >= 20 else "",
                    "urls": urls,
                    "trigrams": char_trigrams(canon[:300]),
                    "is_fwd": is_fwd_like,
                })
                recent_ids.append((mid, ts))

    posts.sort(key=lambda x: (x["ts"], x["id"]))
    print(f"[Data] Loaded {len(posts):,} informative posts & {len(human_bayan_by_target)} human bayan tags in {time.time()-t0:.1f}s")
    return posts, human_bayan_by_target


# ---------------------------------------------------------------------------
# Step 2: Embed All Informative Posts with USER2-small on MPS (cached on disk)
# ---------------------------------------------------------------------------
@torch.no_grad()
def embed_texts_user2(texts: list[str], batch_size: int = 192) -> np.ndarray:
    cache_path = os.path.join(OUT_DIR, f"user2_embs_{len(texts)}.npy")
    if os.path.exists(cache_path):
        print(f"[Embed] Loading cached USER2 embeddings: {cache_path}")
        return np.load(cache_path)

    print(f"[Embed] Encoding {len(texts):,} texts with {TEXT_MODEL_ID} on {DEVICE}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(TEXT_MODEL_ID)
    model = AutoModel.from_pretrained(TEXT_MODEL_ID, torch_dtype=torch.float16 if DEVICE.type == "mps" else torch.float32).to(DEVICE).eval()

    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id
    pad_id = tok.pad_token_id
    prefix_ids = tok.encode("clustering: ", add_special_tokens=False)

    # Pre-tokenize with head(192)+tail(62) truncation (max 256 tokens including CLS/SEP)
    all_ids = []
    for txt in texts:
        body = tok.encode(txt, add_special_tokens=False)
        ids = prefix_ids + body
        if len(ids) > 254:
            ids = ids[:192] + ids[-62:]
        all_ids.append([cls_id] + ids + [sep_id])

    # Sort by length for minimal padding waste
    order = sorted(range(len(all_ids)), key=lambda i: len(all_ids[i]))
    embs = np.zeros((len(texts), EMB_DIM), dtype=np.float32)

    for start in range(0, len(order), batch_size):
        chunk_idx = order[start : start + batch_size]
        max_l = max(len(all_ids[i]) for i in chunk_idx)
        inp = torch.full((len(chunk_idx), max_l), pad_id, dtype=torch.long)
        mask = torch.zeros((len(chunk_idx), max_l), dtype=torch.long)
        for bi, orig_i in enumerate(chunk_idx):
            seq = all_ids[orig_i]
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long)
            mask[bi, : len(seq)] = 1

        inp = inp.to(DEVICE)
        mask = mask.to(DEVICE)
        out = model(input_ids=inp, attention_mask=mask).last_hidden_state.float()
        m_f = mask.unsqueeze(-1).float()
        pooled = (out * m_f).sum(dim=1) / m_f.sum(dim=1).clamp(min=1.0)
        pooled = F.normalize(pooled, p=2, dim=-1).cpu().numpy()
        for bi, orig_i in enumerate(chunk_idx):
            embs[orig_i] = pooled[bi]

        if (start // batch_size) % 40 == 0:
            print(f"  encoded {min(start + batch_size, len(order)):,}/{len(order):,} ({time.time()-t0:.1f}s)")

    np.save(cache_path, embs)
    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    print(f"[Embed] Done in {time.time()-t0:.1f}s")
    return embs


# ---------------------------------------------------------------------------
# Step 3: Embed Real Parilka Photos + Realistic Meme/Crop/Watermark Variants with DINOv2-small
# ---------------------------------------------------------------------------
def make_image_variant(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    w, h = img.size
    out = img.convert("RGB")
    if kind == "recompress":
        buf = io.BytesIO()
        out.save(buf, format="JPEG", quality=rng.randint(28, 65))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    elif kind == "crop":
        dx = int(w * rng.uniform(0.03, 0.12))
        dy = int(h * rng.uniform(0.03, 0.12))
        return out.crop((dx, dy, max(dx + 16, w - dx), max(dy + 16, h - dy)))
    elif kind == "watermark":
        out = out.copy()
        draw = ImageDraw.Draw(out)
        bar_h = max(14, int(h * rng.uniform(0.05, 0.10)))
        y0 = h - bar_h if rng.random() < 0.7 else 0
        draw.rectangle([0, y0, w, y0 + bar_h], fill=(20, 20, 20))
        draw.text((10, y0 + 2), "@topor_news_channel", fill=(230, 230, 230))
        return out
    elif kind == "screenshot_bars":
        pad = max(12, int(h * 0.10))
        bg = (0, 0, 0) if rng.random() < 0.6 else (245, 245, 245)
        canvas = Image.new("RGB", (w, h + 2 * pad), bg)
        canvas.paste(out, (0, pad))
        return canvas
    elif kind == "color_resize":
        out = ImageEnhance.Brightness(out).enhance(rng.uniform(0.85, 1.15))
        out = ImageEnhance.Contrast(out).enhance(rng.uniform(0.85, 1.18))
        out = out.resize((max(64, int(w * 0.6)), max(64, int(h * 0.6))), Image.Resampling.BILINEAR)
        return out
    return out


@torch.no_grad()
def build_vision_bank():
    paths = sorted(glob.glob(os.path.join(REAL_PHOTOS_DIR, "*.jpg")))
    if not paths:
        print("[Vision] Warning: no real photos found, skipping vision bank")
        return []
    print(f"[Vision] Embedding {len(paths)} real Parilka photos + 5 variants each with {VIS_MODEL_ID} on {DEVICE}...")
    model = AutoModel.from_pretrained(VIS_MODEL_ID).to(DEVICE).eval()
    rng = random.Random(SEED + 7)
    bank = []
    variants = ["orig", "recompress", "crop", "watermark", "screenshot_bars", "color_resize"]
    for pi, p in enumerate(paths):
        try:
            base = Image.open(p).convert("RGB")
        except Exception:
            continue
        group = []
        tensors = []
        dhashes = []
        for vk in variants:
            im = base if vk == "orig" else make_image_variant(base, vk, rng)
            tensors.append(image_to_tensor_224(im))
            dhashes.append(compute_dhash64(im))
        batch = torch.stack(tensors, dim=0).to(DEVICE)
        out = model(pixel_values=batch).last_hidden_state[:, 0, :].float()
        embs = F.normalize(out, p=2, dim=-1).cpu().numpy()
        for vi, vk in enumerate(variants):
            group.append({"kind": vk, "emb": embs[vi], "dhash": dhashes[vi], "path": os.path.basename(p)})
        bank.append(group)

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    # Check visual self-similarity vs cross-photo similarity
    same_sims, diff_sims = [], []
    for i, g in enumerate(bank):
        for v in g[1:]:
            same_sims.append(float(np.dot(g[0]["emb"], v["emb"])))
        for j, g2 in enumerate(bank):
            if i != j:
                diff_sims.append(float(np.dot(g[0]["emb"], g2[0]["emb"])))
    print(f"[Vision] Bank ready ({len(bank)} photos): same-photo cos={np.mean(same_sims):.3f} (min={np.min(same_sims):.3f}), diff-photo cos={np.mean(diff_sims):.3f} (max={np.max(diff_sims):.3f})")
    return bank


# ---------------------------------------------------------------------------
# Step 4: Teacher Verification (ARGA100/ru-reranker-modernbert-small) on Borderline Pairs
# ---------------------------------------------------------------------------
@torch.no_grad()
def verify_borderline_pairs_with_teacher(pairs_text: list[tuple[str, str]], batch_size: int = 64) -> np.ndarray:
    if not pairs_text:
        return np.zeros((0,), dtype=np.float32)
    print(f"[Teacher] Scoring {len(pairs_text):,} borderline pairs with {RERANKER_ID} on {DEVICE}...")
    t0 = time.time()
    tok = AutoTokenizer.from_pretrained(RERANKER_ID)
    model = AutoModelForSequenceClassification.from_pretrained(
        RERANKER_ID, torch_dtype=torch.float16 if DEVICE.type == "mps" else torch.float32
    ).to(DEVICE).eval()

    scores = np.zeros((len(pairs_text),), dtype=np.float32)
    for start in range(0, len(pairs_text), batch_size):
        chunk = pairs_text[start : start + batch_size]
        enc = tok(
            [a[:400] for a, _ in chunk],
            [b[:400] for _, b in chunk],
            padding=True,
            truncation=True,
            max_length=256,
            return_tensors="pt",
        ).to(DEVICE)
        logits = model(**enc).logits.float()
        if logits.shape[-1] == 1:
            probs = torch.sigmoid(logits.squeeze(-1))
        else:
            probs = F.softmax(logits, dim=-1)[:, -1]
        scores[start : start + len(chunk)] = probs.cpu().numpy()

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()
    print(f"[Teacher] Scored in {time.time()-t0:.1f}s (mean={scores.mean():.3f}, >0.5={(scores > 0.5).mean()*100:.1f}%)")
    return scores


# ---------------------------------------------------------------------------
# Step 5: Mine 7-Day Rolling Window Samples + Temporal Split + Multimodal Mix
# ---------------------------------------------------------------------------
TS_NOV1 = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
TS_DEC1 = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())


def mine_dataset(posts: list[dict], embs: np.ndarray, human_labels: dict, vis_bank: list):
    print("[Mine] Running 7-day sliding window retrieval across Parilka archive...")
    t0 = time.time()
    N = len(posts)
    ts_arr = np.array([p["ts"] for p in posts], dtype=np.int64)

    # Scan in rolling 7-day window using fast matrix-vector dot products
    left = 0
    raw_samples = []
    borderline_indices = []
    borderline_texts = []

    for i in range(N):
        ti = ts_arr[i]
        while left < i and ti - ts_arr[left] > SEVEN_DAYS_SEC:
            left += 1
        # Keep only posts with actual text for text window
        if i - left == 0 or len(posts[i]["canon"]) < 12:
            continue

        # Vectorized cosine similarity against 7d window
        win_embs = embs[left:i]
        sims = win_embs @ embs[i]  # [W]
        # Top-K candidates (or top 12 to compute stats)
        W = len(sims)
        top_n = min(15, W)
        if W > top_n:
            part = np.argpartition(sims, -top_n)[-top_n:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]

        p_q = posts[i]
        urls_q = set(p_q["urls"])
        sha_q = p_q["sha"]
        tri_q = p_q["trigrams"]

        # Also check exact URL / SHA matches anywhere in window (even if cos slightly lower)
        cand_idxs = list(order)
        if urls_q or sha_q:
            for j_rel in range(W):
                j = left + j_rel
                if (sha_q and posts[j]["sha"] == sha_q) or (urls_q and urls_q.intersection(posts[j]["urls"])):
                    if j_rel not in cand_idxs:
                        cand_idxs.append(j_rel)

        # Build scored candidates
        cands = []
        cnt_75 = cnt_82 = cnt_88 = cnt_94 = 0
        cnt_1h = cnt_24h = cnt_72h = 0
        match_authors = set()
        first_dt = 0.0
        last_dt = float(SEVEN_DAYS_SEC)
        has_match = False

        # Compute window aggregates across ALL items with sim >= 0.75
        high_mask = sims >= 0.75
        high_rels = np.where(high_mask)[0]
        for j_rel in high_rels:
            j = left + int(j_rel)
            dt = float(ti - ts_arr[j])
            if dt <= 0:
                continue
            s = float(sims[j_rel])
            # Ignore same-author ultra-fast double-tap (< 120s)
            if posts[j]["from_id"] == p_q["from_id"] and dt < 120.0:
                continue
            if s >= 0.75: cnt_75 += 1
            if s >= 0.82: cnt_82 += 1
            if s >= 0.88: cnt_88 += 1
            if s >= 0.94: cnt_94 += 1
            if s >= 0.82:
                has_match = True
                if dt <= 3600: cnt_1h += 1
                if dt <= 86400: cnt_24h += 1
                if dt <= 3 * 86400: cnt_72h += 1
                match_authors.add(posts[j]["from_id"])
                if dt > first_dt: first_dt = dt
                if dt < last_dt: last_dt = dt

        for j_rel in cand_idxs:
            j = left + int(j_rel)
            dt = float(ti - ts_arr[j])
            if dt <= 0:
                continue
            pj = posts[j]
            same_sender = 1.0 if pj["from_id"] == p_q["from_id"] else 0.0
            if same_sender > 0.5 and dt < 120.0:
                continue
            cos_t = float(sims[j_rel])
            ex_txt = 1.0 if (sha_q and pj["sha"] == sha_q) else 0.0
            url_m = 1.0 if (urls_q and bool(urls_q.intersection(pj["urls"]))) else 0.0
            jacc = trigram_jaccard(tri_q, pj["trigrams"])
            rank_score = max(cos_t, ex_txt, url_m)
            cands.append({
                "j": j,
                "rank": rank_score,
                "cos_t": cos_t,
                "cos_v": 0.0,
                "exact_text": ex_txt,
                "exact_media": 0.0,
                "phash_sim": 0.0,
                "trigram_jacc": jacc,
                "url_match": url_m,
                "same_fwd_channel": 0.0,
                "same_fwd_msg_id": 0.0,
                "same_sender": same_sender,
                "dt": dt,
                "has_t": 1.0,
                "has_v": 0.0,
                "len": len(pj["text"]),
            })

        cands.sort(key=lambda x: x["rank"], reverse=True)
        cands = cands[:TOP_K]
        if not cands:
            continue

        top = cands[0]
        is_exact = (top["exact_text"] > 0.5) or (top["url_match"] > 0.5) or (top["trigram_jacc"] >= 0.72)
        human_lbl = human_labels.get(p_q["id"], None)

        # Keep ALL potential positives, ALL hard negatives (cos 0.65..0.88), ALL human labels,
        # and a clean random sample of easy negatives (for realistic natural prior!)
        is_interesting = is_exact or (top["cos_t"] >= 0.68) or (human_lbl is not None)
        if not is_interesting:
            # Keep 12% of easy fresh posts (more in Dec test for realistic evaluation)
            keep_p = 0.25 if ti >= TS_DEC1 else 0.08
            if random.random() > keep_p:
                continue

        if is_exact:
            has_match = True
            cnt_94 = max(cnt_94, 1)
            cnt_88 = max(cnt_88, 1)
            cnt_82 = max(cnt_82, 1)
            first_dt = max(first_dt, top["dt"])
            last_dt = min(last_dt, top["dt"])

        w_stats = {
            "cnt_75": cnt_75, "cnt_82": cnt_82, "cnt_88": cnt_88, "cnt_94": cnt_94,
            "cnt_1h": cnt_1h, "cnt_24h": cnt_24h, "cnt_72h": cnt_72h,
            "distinct_authors": len(match_authors),
            "max_cos_t": top["cos_t"], "max_cos_v": 0.0, "max_phash_sim": 0.0,
            "first_dt": first_dt, "last_dt": last_dt if has_match else 0.0,
            "has_match": has_match,
        }

        split = "train" if ti < TS_NOV1 else ("val" if ti < TS_DEC1 else "test")
        sample = {
            "split": split,
            "q_idx": i,
            "q_ts": int(ti),
            "q_len": len(p_q["text"]),
            "q_is_fwd": p_q["is_fwd"],
            "cands": cands,
            "w_stats": w_stats,
            "is_exact": is_exact,
            "human_lbl": human_lbl,
            "teacher_score": 1.0 if is_exact else (0.0 if top["cos_t"] < 0.68 else None),
        }
        idx_in_list = len(raw_samples)
        raw_samples.append(sample)

        if sample["teacher_score"] is None:
            borderline_indices.append(idx_in_list)
            borderline_texts.append((p_q["text"], posts[top["j"]]["text"]))

    print(f"[Mine] Mined {len(raw_samples):,} text samples ({len(borderline_indices):,} borderline for teacher) in {time.time()-t0:.1f}s")

    # Teacher verification on borderline pairs (cap at 6000 for speed, prioritize highest cos_t)
    if len(borderline_indices) > 6000:
        ranked_bl = sorted(
            range(len(borderline_indices)),
            key=lambda k: raw_samples[borderline_indices[k]]["cands"][0]["cos_t"],
            reverse=True,
        )[:6000]
        sel_idx = [borderline_indices[k] for k in ranked_bl]
        sel_txt = [borderline_texts[k] for k in ranked_bl]
    else:
        sel_idx = borderline_indices
        sel_txt = borderline_texts

    t_scores = verify_borderline_pairs_with_teacher(sel_txt)
    for k, s_idx in enumerate(sel_idx):
        raw_samples[s_idx]["teacher_score"] = float(t_scores[k])

    # Assign 4-class labels consistently
    def assign_label(s: dict) -> int:
        top = s["cands"][0]
        ws = s["w_stats"]
        t_sc = s["teacher_score"] if s["teacher_score"] is not None else 0.0
        hl = s["human_lbl"]

        # Confirm real match in 7d window
        confirmed_match = s["is_exact"] or (top["cos_t"] >= 0.90 and t_sc >= 0.60) or (top["cos_t"] >= 0.84 and t_sc >= 0.82)
        if not confirmed_match:
            # Evidence-backed rule: never force positive without match in 7d window
            return 0

        # Confirmed match! Determine severity (1=баян, 2=супер, 3=гига)
        if hl is not None and hl >= 1:
            return int(hl)

        repeats = max(ws["cnt_88"], 1 if confirmed_match else 0)
        first_dt = ws["first_dt"] if ws["first_dt"] > 0 else top["dt"]
        strong_dup = s["is_exact"] or top["cos_t"] >= 0.92

        if repeats >= 3 or (strong_dup and first_dt >= 4 * 86400 and repeats >= 2):
            return 3
        if repeats == 2 or (strong_dup and first_dt >= 48 * 3600):
            return 2
        return 1

    # Materialize numpy arrays per split
    splits_data = {"train": [], "val": [], "test": []}
    for s in raw_samples:
        if s["teacher_score"] is None:
            continue
        y = assign_label(s)
        qi = s["q_idx"]
        e_t_q = embs[qi]
        e_v_q = np.zeros((EMB_DIM,), dtype=np.float32)
        e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
        e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
        has_t_k = np.zeros((TOP_K, 1), dtype=np.float32)
        has_v_k = np.zeros((TOP_K, 1), dtype=np.float32)
        for ci, c in enumerate(s["cands"]):
            e_t_k[ci] = embs[c["j"]]
            has_t_k[ci, 0] = 1.0
        pf, vm, gf = build_pair_and_global_features(
            1.0, 0.0, s["q_len"], s["q_is_fwd"], s["cands"], s["w_stats"]
        )
        splits_data[s["split"]].append((e_t_q, e_v_q, 1.0, 0.0, e_t_k, e_v_k, has_t_k, has_v_k, pf, vm, gf, y))

    # Add synthetic temporal/multiplicity + multimodal (real DINOv2 photos!) examples to train/val/test
    rng = random.Random(SEED + 99)
    # Pool of clean embeddings per split for realistic background distractors
    split_emb_pools = {
        sp: [row[0] for row in splits_data[sp][:2000]] for sp in ("train", "val", "test")
    }
    n_vis_photos = len(vis_bank)
    # Disjoint photo split: train photos [0..15], val [16..18], test [19..22]
    photo_splits = {
        "train": list(range(0, max(1, n_vis_photos - 7))),
        "val": list(range(max(1, n_vis_photos - 7), max(2, n_vis_photos - 4))),
        "test": list(range(max(2, n_vis_photos - 4), n_vis_photos)),
    }

    def add_multimodal_and_temporal_aug(sp: str, n_vis_samples: int, n_temp_samples: int):
        pool = split_emb_pools[sp]
        p_ids = photo_splits[sp]
        if not pool:
            return
        # 1) Vision + Multimodal samples (photo-only & photo+caption, classes 0,1,2,3)
        if p_ids and n_vis_photos >= 4:
            for _ in range(n_vis_samples):
                target_cls = rng.choices([0, 1, 2, 3], weights=[0.42, 0.24, 0.19, 0.15])[0]
                pi = rng.choice(p_ids)
                group = vis_bank[pi]
                q_var = rng.choice(group)
                has_t = 1.0 if rng.random() < 0.55 else 0.0
                e_t_q = rng.choice(pool) if has_t > 0.5 else np.zeros((EMB_DIM,), dtype=np.float32)
                e_v_q = q_var["emb"]
                q_len = rng.randint(40, 260) if has_t > 0.5 else 0

                e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                has_t_k = np.zeros((TOP_K, 1), dtype=np.float32)
                has_v_k = np.zeros((TOP_K, 1), dtype=np.float32)
                cands = []

                if target_cls == 0:
                    # Different photos (visual hard negatives / fresh meme)
                    other_ids = [x for x in range(n_vis_photos) if x != pi]
                    n_c = rng.randint(1, TOP_K)
                    for ci in range(n_c):
                        oi = rng.choice(other_ids)
                        ov = rng.choice(vis_bank[oi])
                        dt = rng.uniform(300, SEVEN_DAYS_SEC)
                        htk = 1.0 if rng.random() < 0.5 else 0.0
                        etk = rng.choice(pool) if htk > 0.5 else np.zeros((EMB_DIM,), dtype=np.float32)
                        cos_t = float(np.dot(e_t_q, etk)) if (has_t > 0.5 and htk > 0.5) else 0.0
                        # Keep text non-duplicate for class 0
                        if cos_t > 0.72:
                            cos_t = rng.uniform(0.1, 0.55)
                            htk = 0.0
                            etk = np.zeros((EMB_DIM,), dtype=np.float32)
                        cos_v = float(np.dot(e_v_q, ov["emb"]))
                        psim = hamming_sim64(q_var["dhash"], ov["dhash"])
                        e_t_k[ci] = etk
                        e_v_k[ci] = ov["emb"]
                        has_t_k[ci, 0] = htk
                        has_v_k[ci, 0] = 1.0
                        cands.append({
                            "cos_t": cos_t, "cos_v": cos_v, "exact_text": 0.0, "exact_media": 0.0,
                            "phash_sim": psim, "trigram_jacc": 0.0, "url_match": 0.0,
                            "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0, "same_sender": 0.0,
                            "dt": dt, "has_t": htk, "has_v": 1.0, "len": rng.randint(0, 200),
                        })
                    ws = {
                        "cnt_75": 0, "cnt_82": 0, "cnt_88": 0, "cnt_94": 0,
                        "cnt_1h": 0, "cnt_24h": 0, "cnt_72h": 0, "distinct_authors": 0,
                        "max_cos_t": max((c["cos_t"] for c in cands), default=0.0),
                        "max_cos_v": max((c["cos_v"] for c in cands), default=0.0),
                        "max_phash_sim": max((c["phash_sim"] for c in cands), default=0.0),
                        "first_dt": 0.0, "last_dt": 0.0, "has_match": False,
                    }
                else:
                    # Positive visual repost (1=баян, 2=супер, 3=гига)
                    if target_cls == 1:
                        n_rep = 1
                        dts = [rng.uniform(5, 600) if rng.random() < 0.35 else rng.uniform(600, 44 * 3600)]
                    elif target_cls == 2:
                        if rng.random() < 0.65:
                            n_rep = 2
                            dts = sorted([rng.uniform(5, 48 * 3600), rng.uniform(20, 90 * 3600)])
                        else:
                            n_rep = 1
                            dts = [rng.uniform(50 * 3600, 95 * 3600)]
                    else:
                        if rng.random() < 0.70:
                            n_rep = rng.randint(3, 5)
                            dts = sorted([rng.uniform(10, SEVEN_DAYS_SEC) for _ in range(n_rep)])
                        else:
                            n_rep = 2
                            dts = [rng.uniform(3600, 48 * 3600), rng.uniform(100 * 3600, SEVEN_DAYS_SEC)]

                    for ci in range(min(n_rep, TOP_K)):
                        ov = rng.choice(group)
                        dt = dts[ci]
                        same_txt = (has_t > 0.5) and (rng.random() < 0.45)
                        if same_txt:
                            alpha = rng.uniform(0.89, 0.995)
                            other = rng.choice(pool)
                            etk = alpha * e_t_q + math.sqrt(max(1e-6, 1.0 - alpha * alpha)) * other
                            etk /= (np.linalg.norm(etk) + 1e-8)
                            htk = 1.0
                            cos_t = float(np.dot(e_t_q, etk))
                        else:
                            etk = np.zeros((EMB_DIM,), dtype=np.float32)
                            htk = 0.0
                            cos_t = 0.0
                        cos_v = float(np.dot(e_v_q, ov["emb"]))
                        # Ensure cropped/watermarked low-dhash cases are well represented!
                        psim = hamming_sim64(q_var["dhash"], ov["dhash"])
                        if rng.random() < 0.35:
                            psim = rng.uniform(0.45, 0.75)
                        ex_med = 1.0 if (q_var["kind"] == ov["kind"] and rng.random() < 0.3) else 0.0
                        e_t_k[ci] = etk
                        e_v_k[ci] = ov["emb"]
                        has_t_k[ci, 0] = htk
                        has_v_k[ci, 0] = 1.0
                        cands.append({
                            "cos_t": cos_t, "cos_v": cos_v, "exact_text": 1.0 if same_txt and rng.random() < 0.3 else 0.0,
                            "exact_media": ex_med, "phash_sim": psim,
                            "trigram_jacc": rng.uniform(0.10, 0.90) if same_txt else 0.0,
                            "url_match": 0.0,
                            "same_fwd_channel": 1.0 if rng.random() < 0.4 else 0.0,
                            "same_fwd_msg_id": 1.0 if (ex_med > 0.5 and rng.random() < 0.4) else 0.0,
                            "same_sender": 1.0 if rng.random() < 0.35 else 0.0,
                            "dt": dt, "has_t": htk, "has_v": 1.0,
                            "len": q_len if same_txt else 0,
                        })
                    # Fill remaining slots (up to random total 1..TOP_K) with realistic unrelated background posts!
                    n_total = rng.randint(len(cands), TOP_K)
                    other_ids = [x for x in range(n_vis_photos) if x != pi]
                    for ci in range(len(cands), n_total):
                        if rng.random() < 0.5 and other_ids:
                            ov = rng.choice(vis_bank[rng.choice(other_ids)])
                            e_v_k[ci] = ov["emb"]
                            has_v_k[ci, 0] = 1.0
                            cv = float(np.dot(e_v_q, ov["emb"]))
                        else:
                            cv = 0.0
                        etk = rng.choice(pool)
                        e_t_k[ci] = etk
                        has_t_k[ci, 0] = 1.0
                        cands.append({
                            "cos_t": float(np.dot(e_t_q, etk)) if has_t > 0.5 else 0.0,
                            "cos_v": cv, "exact_text": 0.0, "exact_media": 0.0,
                            "phash_sim": rng.uniform(0.35, 0.62) if cv > 0 else 0.0,
                            "trigram_jacc": rng.uniform(0.0, 0.12), "url_match": 0.0,
                            "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0,
                            "same_sender": 1.0 if rng.random() < 0.3 else 0.0,
                            "dt": rng.uniform(5, SEVEN_DAYS_SEC), "has_t": 1.0, "has_v": has_v_k[ci, 0],
                            "len": rng.randint(20, 300),
                        })
                    ws = {
                        "cnt_75": n_rep, "cnt_82": n_rep, "cnt_88": n_rep,
                        "cnt_94": sum(1 for c in cands[:n_rep] if max(c["cos_t"], c["cos_v"]) >= 0.94 or c["exact_media"] > 0.5),
                        "cnt_1h": sum(1 for d in dts if d <= 3600),
                        "cnt_24h": sum(1 for d in dts if d <= 86400),
                        "cnt_72h": sum(1 for d in dts if d <= 72 * 3600),
                        "distinct_authors": min(n_rep, rng.randint(1, max(1, n_rep))),
                        "max_cos_t": max(c["cos_t"] for c in cands),
                        "max_cos_v": max(c["cos_v"] for c in cands),
                        "max_phash_sim": max(c["phash_sim"] for c in cands),
                        "first_dt": max(dts), "last_dt": min(dts), "has_match": True,
                    }
                q_is_fwd_v = 1.0 if rng.random() < 0.55 else 0.0
                pf, vm, gf = build_pair_and_global_features(has_t, 1.0, q_len, q_is_fwd_v, cands, ws)
                splits_data[sp].append((e_t_q, e_v_q, has_t, 1.0, e_t_k, e_v_k, has_t_k, has_v_k, pf, vm, gf, target_cls))

        # 2) Balanced text-only temporal/multiplicity samples (exact cosine geometry + background distractors!)
        for _ in range(n_temp_samples):
            target_cls = rng.choices([0, 1, 2, 3], weights=[0.25, 0.25, 0.25, 0.25])[0]
            e_t_q = rng.choice(pool)
            e_v_q = np.zeros((EMB_DIM,), dtype=np.float32)
            q_len = rng.randint(60, 480)
            e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            has_t_k = np.zeros((TOP_K, 1), dtype=np.float32)
            has_v_k = np.zeros((TOP_K, 1), dtype=np.float32)
            cands = []

            if target_cls == 0:
                # Hard negative: same-topic Russian news can reach cos 0.55..0.85 without being a repost!
                n_c = rng.randint(1, TOP_K)
                for ci in range(n_c):
                    etk = rng.choice(pool)
                    # Gram-Schmidt orthogonalized blend for EXACT target cosine
                    proj = float(np.dot(etk, e_t_q))
                    perp = etk - proj * e_t_q
                    perp /= (np.linalg.norm(perp) + 1e-8)
                    alpha = rng.uniform(0.55, 0.85) if ci == 0 else rng.uniform(0.20, 0.72)
                    mix = alpha * e_t_q + math.sqrt(max(1e-6, 1.0 - alpha * alpha)) * perp
                    cos_t = float(np.dot(e_t_q, mix))
                    e_t_k[ci] = mix
                    has_t_k[ci, 0] = 1.0
                    cands.append({
                        "cos_t": cos_t, "cos_v": 0.0, "exact_text": 0.0, "exact_media": 0.0,
                        "phash_sim": 0.0, "trigram_jacc": rng.uniform(0.02, 0.22), "url_match": 0.0,
                        "same_fwd_channel": 1.0 if rng.random() < 0.3 else 0.0,
                        "same_fwd_msg_id": 0.0, "same_sender": 1.0 if rng.random() < 0.35 else 0.0,
                        "dt": rng.uniform(5, SEVEN_DAYS_SEC), "has_t": 1.0, "has_v": 0.0,
                        "len": rng.randint(60, 480),
                    })
                cands.sort(key=lambda x: x["cos_t"], reverse=True)
                ws = {
                    "cnt_75": sum(1 for c in cands if c["cos_t"] >= 0.75),
                    "cnt_82": sum(1 for c in cands if c["cos_t"] >= 0.82),
                    "cnt_88": 0, "cnt_94": 0,
                    "cnt_1h": sum(1 for c in cands if c["cos_t"] >= 0.82 and c["dt"] <= 3600),
                    "cnt_24h": sum(1 for c in cands if c["cos_t"] >= 0.82 and c["dt"] <= 86400),
                    "cnt_72h": sum(1 for c in cands if c["cos_t"] >= 0.82 and c["dt"] <= 72 * 3600),
                    "distinct_authors": 1 if any(c["cos_t"] >= 0.82 for c in cands) else 0,
                    "max_cos_t": cands[0]["cos_t"], "max_cos_v": 0.0, "max_phash_sim": 0.0,
                    "first_dt": max((c["dt"] for c in cands if c["cos_t"] >= 0.82), default=0.0),
                    "last_dt": min((c["dt"] for c in cands if c["cos_t"] >= 0.82), default=0.0),
                    "has_match": any(c["cos_t"] >= 0.82 for c in cands),
                }
            else:
                if target_cls == 1:
                    n_rep = 1
                    dts = [rng.uniform(5, 600) if rng.random() < 0.35 else rng.uniform(600, 44 * 3600)]
                elif target_cls == 2:
                    if rng.random() < 0.65:
                        n_rep = 2
                        dts = sorted([rng.uniform(5, 48 * 3600), rng.uniform(20, 90 * 3600)])
                    else:
                        n_rep = 1
                        dts = [rng.uniform(50 * 3600, 95 * 3600)]
                else:
                    if rng.random() < 0.70:
                        n_rep = rng.randint(3, 5)
                        dts = sorted([rng.uniform(10, SEVEN_DAYS_SEC) for _ in range(n_rep)])
                    else:
                        n_rep = 2
                        dts = [rng.uniform(3600, 48 * 3600), rng.uniform(100 * 3600, SEVEN_DAYS_SEC)]

                for ci in range(min(n_rep, TOP_K)):
                    is_exact_fwd = rng.random() < 0.35
                    # Exact cosine blend: paraphrases cosT in [0.89, 0.985], exact in [0.97, 1.0]
                    alpha = rng.uniform(0.97, 1.0) if is_exact_fwd else rng.uniform(0.89, 0.98)
                    other = rng.choice(pool)
                    proj = float(np.dot(other, e_t_q))
                    perp = other - proj * e_t_q
                    perp /= (np.linalg.norm(perp) + 1e-8)
                    etk = alpha * e_t_q + math.sqrt(max(0.0, 1.0 - alpha * alpha)) * perp
                    cos_t = float(np.dot(e_t_q, etk))
                    e_t_k[ci] = etk
                    has_t_k[ci, 0] = 1.0
                    cands.append({
                        "cos_t": cos_t, "cos_v": 0.0,
                        "exact_text": 1.0 if (is_exact_fwd and rng.random() < 0.6) else 0.0,
                        "exact_media": 0.0, "phash_sim": 0.0,
                        # Realistic paraphrase trigram Jaccard can be as low as 0.06!
                        "trigram_jacc": rng.uniform(0.75, 1.0) if is_exact_fwd else rng.uniform(0.06, 0.65),
                        "url_match": 1.0 if (is_exact_fwd and rng.random() < 0.4) else 0.0,
                        "same_fwd_channel": 1.0 if is_exact_fwd else (1.0 if rng.random() < 0.25 else 0.0),
                        "same_fwd_msg_id": 1.0 if (is_exact_fwd and rng.random() < 0.5) else 0.0,
                        "same_sender": 1.0 if rng.random() < 0.35 else 0.0, "dt": dts[ci], "has_t": 1.0, "has_v": 0.0,
                        "len": int(q_len * rng.uniform(0.70, 1.20)),
                    })
                # Fill remaining slots with realistic unrelated background distractors!
                n_total = rng.randint(len(cands), TOP_K)
                for ci in range(len(cands), n_total):
                    etk = rng.choice(pool)
                    proj = float(np.dot(etk, e_t_q))
                    perp = etk - proj * e_t_q
                    perp /= (np.linalg.norm(perp) + 1e-8)
                    alpha = rng.uniform(0.15, 0.72)
                    mix = alpha * e_t_q + math.sqrt(max(1e-6, 1.0 - alpha * alpha)) * perp
                    e_t_k[ci] = mix
                    has_t_k[ci, 0] = 1.0
                    cands.append({
                        "cos_t": float(np.dot(e_t_q, mix)), "cos_v": 0.0,
                        "exact_text": 0.0, "exact_media": 0.0, "phash_sim": 0.0,
                        "trigram_jacc": rng.uniform(0.0, 0.14), "url_match": 0.0,
                        "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0,
                        "same_sender": 1.0 if rng.random() < 0.3 else 0.0,
                        "dt": rng.uniform(5, SEVEN_DAYS_SEC), "has_t": 1.0, "has_v": 0.0,
                        "len": rng.randint(40, 400),
                    })
                ws = {
                    "cnt_75": sum(1 for c in cands if c["cos_t"] >= 0.75),
                    "cnt_82": n_rep,
                    "cnt_88": sum(1 for c in cands[:n_rep] if c["cos_t"] >= 0.88 or c["exact_text"] > 0.5 or c["url_match"] > 0.5),
                    "cnt_94": sum(1 for c in cands[:n_rep] if c["cos_t"] >= 0.94 or c["exact_text"] > 0.5),
                    "cnt_1h": sum(1 for d in dts if d <= 3600),
                    "cnt_24h": sum(1 for d in dts if d <= 86400),
                    "cnt_72h": sum(1 for d in dts if d <= 72 * 3600),
                    "distinct_authors": min(n_rep, rng.randint(1, max(1, n_rep))),
                    "max_cos_t": max(c["cos_t"] for c in cands), "max_cos_v": 0.0, "max_phash_sim": 0.0,
                    "first_dt": max(dts), "last_dt": min(dts), "has_match": True,
                }
            q_is_fwd_t = 1.0 if rng.random() < 0.55 else 0.0
            pf, vm, gf = build_pair_and_global_features(1.0, 0.0, q_len, q_is_fwd_t, cands, ws)
            splits_data[sp].append((e_t_q, e_v_q, 1.0, 0.0, e_t_k, e_v_k, has_t_k, has_v_k, pf, vm, gf, target_cls))

    add_multimodal_and_temporal_aug("train", n_vis_samples=2400, n_temp_samples=2000)
    add_multimodal_and_temporal_aug("val", n_vis_samples=400, n_temp_samples=350)
    add_multimodal_and_temporal_aug("test", n_vis_samples=400, n_temp_samples=350)

    for sp in ("train", "val", "test"):
        ys = [row[-1] for row in splits_data[sp]]
        cnts = [ys.count(c) for c in range(NUM_CLASSES)]
        print(f"  split={sp:5s}: total={len(ys):5d}, classes [норм, 🪗, 🪗🪗, 🪗🪗🪗] = {cnts}")
    return splits_data


# ---------------------------------------------------------------------------
# Step 6: Train BayanFusionHead + Temperature Scaling Calibration
# ---------------------------------------------------------------------------
def collate_split(rows: list):
    B = len(rows)
    return {
        "e_t_q": torch.tensor(np.stack([r[0] for r in rows]), dtype=torch.float32),
        "e_v_q": torch.tensor(np.stack([r[1] for r in rows]), dtype=torch.float32),
        "has_t_q": torch.tensor([[r[2]] for r in rows], dtype=torch.float32),
        "has_v_q": torch.tensor([[r[3]] for r in rows], dtype=torch.float32),
        "e_t_k": torch.tensor(np.stack([r[4] for r in rows]), dtype=torch.float32),
        "e_v_k": torch.tensor(np.stack([r[5] for r in rows]), dtype=torch.float32),
        "has_t_k": torch.tensor(np.stack([r[6] for r in rows]), dtype=torch.float32),
        "has_v_k": torch.tensor(np.stack([r[7] for r in rows]), dtype=torch.float32),
        "pair_feats": torch.tensor(np.stack([r[8] for r in rows]), dtype=torch.float32),
        "valid_mask": torch.tensor(np.stack([r[9] for r in rows]), dtype=torch.float32),
        "global_feats": torch.tensor(np.stack([r[10] for r in rows]), dtype=torch.float32),
        "y": torch.tensor([r[11] for r in rows], dtype=torch.long),
    }


def asymmetric_ordinal_loss(logits: torch.Tensor, y: torch.Tensor, class_weights: torch.Tensor):
    ce = F.cross_entropy(logits, y, weight=class_weights, label_smoothing=0.02)
    probs = F.softmax(logits, dim=-1)
    # Quadratic False-Positive penalty when true class is 0 (норм)
    is_norm = (y == 0).float()
    p_bayan = 1.0 - probs[:, 0]
    fp_pen = ((p_bayan ** 2) * is_norm).sum() / is_norm.sum().clamp(min=1.0)
    # Ordinal EMD loss (encourages 1->2->3 ordering)
    cdf_pred = torch.cumsum(probs, dim=-1)[:, :-1]
    y_oh = F.one_hot(y, NUM_CLASSES).float()
    cdf_true = torch.cumsum(y_oh, dim=-1)[:, :-1]
    emd = F.mse_loss(cdf_pred, cdf_true)
    return ce + 1.8 * fp_pen + 0.5 * emd


def train_and_evaluate(splits_data: dict):
    tr = collate_split(splits_data["train"])
    va = collate_split(splits_data["val"])
    te = collate_split(splits_data["test"])

    # Compute mild inverse-sqrt class weights (slightly favoring class 0 precision)
    ys = tr["y"].numpy()
    counts = np.array([max(1, (ys == c).sum()) for c in range(NUM_CLASSES)], dtype=np.float32)
    w = (counts.sum() / (NUM_CLASSES * counts)) ** 0.5
    w[0] *= 1.35  # Precision-first guardrail for fresh posts!
    class_weights = torch.tensor(w, dtype=torch.float32, device=DEVICE)
    print(f"[Train] Class weights: {[round(float(x), 3) for x in w]}")

    head = BayanFusionHead().to(DEVICE)
    n_params = sum(p.numel() for p in head.parameters())
    print(f"[Train] BayanFusionHead params: {n_params:,}")

    opt = torch.optim.AdamW(head.parameters(), lr=2.5e-3, weight_decay=1e-3)
    epochs = 35
    batch_size = 256
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    best_score = -1.0
    best_state = None
    N_tr = len(ys)

    def run_eval(split_dict, model, temp=1.0):
        model.eval()
        with torch.no_grad():
            d = {k: v.to(DEVICE) for k, v in split_dict.items() if k != "y"}
            logits = model(**d) / temp
            probs = F.softmax(logits, dim=-1).cpu().numpy()
            y_true = split_dict["y"].numpy()
        return logits.cpu(), probs, y_true

    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(N_tr)
        tot_loss = 0.0
        steps = 0
        for s in range(0, N_tr, batch_size):
            idx = perm[s : s + batch_size]
            batch = {k: v[idx].to(DEVICE) for k, v in tr.items()}
            y_b = batch.pop("y")
            # Random sign-flip + channel-permutation invariance on embeddings so proj_t/proj_v
            # NEVER overfit to specific 2026 Parilka topics (preserves exact cosine & L2 geometry!)
            sign_t = (torch.randint(0, 2, (1, EMB_DIM), device=DEVICE).float() * 2.0 - 1.0)
            sign_v = (torch.randint(0, 2, (1, EMB_DIM), device=DEVICE).float() * 2.0 - 1.0)
            perm_t = torch.randperm(EMB_DIM, device=DEVICE)
            perm_v = torch.randperm(EMB_DIM, device=DEVICE)
            batch["e_t_q"] = batch["e_t_q"][:, perm_t] * sign_t
            batch["e_t_k"] = batch["e_t_k"][:, :, perm_t] * sign_t.unsqueeze(1)
            batch["e_v_q"] = batch["e_v_q"][:, perm_v] * sign_v
            batch["e_v_k"] = batch["e_v_k"][:, :, perm_v] * sign_v.unsqueeze(1)
            opt.zero_grad()
            logits = head(**batch)
            loss = asymmetric_ordinal_loss(logits, y_b, class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            _, probs_va, y_va = run_eval(va, head)
            pred_va = probs_va.argmax(axis=-1)
            mf1 = f1_score(y_va, pred_va, average="macro")
            fpr = float((pred_va[y_va == 0] > 0).mean()) if (y_va == 0).any() else 0.0
            score = mf1 - 0.5 * fpr
            print(f"  epoch {ep:2d}/{epochs} | loss={tot_loss/steps:.4f} | val macro-F1={mf1:.4f} | val FPR(fresh)={fpr*100:.2f}%")
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)

    # Temperature Scaling on val
    val_logits, _, y_va = run_eval(va, head)
    log_temp = nn.Parameter(torch.zeros(1))
    t_opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    y_va_t = torch.tensor(y_va, dtype=torch.long)

    def closure():
        t_opt.zero_grad()
        loss = F.cross_entropy(val_logits / torch.exp(log_temp), y_va_t)
        loss.backward()
        return loss

    t_opt.step(closure)
    T = float(torch.exp(log_temp).item())
    T = max(0.5, min(3.0, T))
    print(f"[Calib] Optimal Temperature T = {T:.4f} (baking 1/T into final_out weights)")

    # Bake 1/T into final_out so C++ needs zero runtime division!
    with torch.no_grad():
        head.final_out.weight.div_(T)
        head.final_out.bias.div_(T)

    # Final evaluation on untouched Dec 2026 test split
    _, probs_te, y_te = run_eval(te, head, temp=1.0)
    pred_te = probs_te.argmax(axis=-1)
    # Also test precision-gated decision (bayan only if 1 - p0 >= tau)
    tau = 0.72
    gated_pred = np.where((1.0 - probs_te[:, 0]) >= tau, 1 + probs_te[:, 1:].argmax(axis=-1), 0)

    mf1_raw = f1_score(y_te, pred_te, average="macro")
    fpr_raw = float((pred_te[y_te == 0] > 0).mean())
    mf1_gated = f1_score(y_te, gated_pred, average="macro")
    fpr_gated = float((gated_pred[y_te == 0] > 0).mean())

    # Expected Calibration Error (10 bins)
    conf = probs_te.max(axis=-1)
    acc = (pred_te == y_te).astype(np.float32)
    ece = 0.0
    for b in range(10):
        lo, hi = b / 10.0, (b + 1) / 10.0
        m = (conf > lo) & (conf <= hi)
        if m.any():
            ece += float(m.mean()) * abs(float(acc[m].mean()) - float(conf[m].mean()))

    print("\n=== DEC 2026 TEMPORAL HOLDOUT TEST RESULTS ===")
    print(f"Raw argmax   | Macro-F1 = {mf1_raw:.4f} | FPR(fresh) = {fpr_raw*100:.2f}% | ECE = {ece:.4f}")
    print(f"Gated(0.72)  | Macro-F1 = {mf1_gated:.4f} | FPR(fresh) = {fpr_gated*100:.2f}%")
    print(classification_report(y_te, gated_pred, target_names=["0:норм", "1:баян", "2:супер", "3:гига"], digits=4))
    print("Confusion matrix (rows=true, cols=pred):")
    print(confusion_matrix(y_te, gated_pred))

    ckpt_path = os.path.join(OUT_DIR, "bayan_fusion_head.pt")
    torch.save({
        "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
        "temperature": T,
        "tau_bayan": tau,
        "metrics": {
            "test_macro_f1_raw": float(mf1_raw),
            "test_fpr_raw": float(fpr_raw),
            "test_macro_f1_gated": float(mf1_gated),
            "test_fpr_gated": float(fpr_gated),
            "test_ece": float(ece),
        },
    }, ckpt_path)
    print(f"[Save] Saved trained head to {ckpt_path}")


if __name__ == "__main__":
    posts, human_labels = load_parilka_posts()
    embs = embed_texts_user2([p["text"] for p in posts])
    vis_bank = build_vision_bank()
    splits = mine_dataset(posts, embs, human_labels, vis_bank)
    train_and_evaluate(splits)
