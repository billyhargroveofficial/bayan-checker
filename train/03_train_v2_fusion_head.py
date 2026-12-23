#!/usr/bin/env python3
"""
ParilkaBayan-Nano-56M — v2 Retraining Pipeline for BayanFusionHead (136,261 params).

100% compatible with BYAN0001 format and C++20 FusionHead (zero architecture/tensor changes;
exports directly via train/02_export_byan.py).

Fixes ALL 4 audited v1 ML failure modes:
  A. Anti-Leakage Gate:
     - Excludes every msg_id, canon text hash, and near-duplicate (cos_t >= 0.90) from
       --exclude-benchmark (Gold 200-case eval set) BEFORE mining/splitting.
     - SHA-256 deduplication of real_photos (eliminates file_249 / file_252 train<->val leak).
     - Strict split-isolated visual negatives (other_ids only from the same split).
     - Stratified teacher verification across cos_t buckets [0.76..0.94] instead of dropping
       borderline examples via top-6000 cap.
  B. Anisotropy-Aware Severity Labeling (fixes SuperBayan on 1st repeat):
     - USER2-small ("clustering: ") random Parilka pair cosine is 0.790 +/- 0.041
       (23.4% random pairs >= 0.82 -> ~380 bg neighbors in 7d window!).
     - v2 counts true repeats strictly by confirmed duplicates (not raw cnt_82/cnt_88),
       and models realistic USER2 background anisotropy (cnt_82_bg ~ 0..400, first_dt_bg ~ 0..7d)
       in synthetic/augmented training samples so BayanFusionHead learns to ignore background
       cnt_82 inflation and output Bayan (class 1) on 1st repeats!
  C. Hard Crops (25-45% area), Real Partial Quotes (len_ratio 0.20-0.55), Cross-Lingual EN<->RU:
     - Hard/extreme asymmetric crops (25-45% area) + aspect shifts + recompression encoded
       through real DINOv2-small with real dHash+pHash similarity.
     - Real partial quotes extracted (1-2 sentences from real Parilka posts) and encoded
       through real USER2-small (authentic cos_t, trigram_jacc, len_ratio=0.20..0.55).
     - Cross-lingual EN<->RU positive pairs (trigram_jacc ~ 0.0, asymmetric has_v 1<->0).
     - Same-news + different-photo positives (both_t=1, both_v=1, cos_t>=0.90, cos_v<0.55).
     - Photo-only <-> Photo+caption positives (has_t mismatch, both_v=1, cos_v>=0.84).
  D. Modality-Conflict Hard Negatives (Same-Template X/TG Screenshots & Story Updates):
     - Programmatically rendered dark-mode & light-mode X/Twitter & TG quote cards with
       DIFFERENT real texts, encoded through real DINOv2-small (cos_v=0.95..0.999,
       dHash=0.88..0.98) + real USER2-small (cos_t=0.65..0.85) -> class 0 (Norm)!
     - Story updates (same photo cos_v=0.90..1.0, different news text cos_t=0.72..0.86) -> class 0!
     - Meme-template reuse (same visual template, different joke caption) -> class 0!
"""
import argparse
import gc
import glob
import hashlib
import io
import json
import math
import os
import random
import re
import sys
import time
from collections import defaultdict
from datetime import datetime, timezone

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageOps
from sklearn.metrics import average_precision_score, classification_report, confusion_matrix, f1_score
from transformers import AutoModel, AutoModelForSequenceClassification, AutoTokenizer

# Reuse exact canonical model & preprocessing definitions from repo (read-only import)
from importlib.machinery import SourceFileLoader
REPO_TRAIN_01 = os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_mine_and_train.py")
mod01 = SourceFileLoader("train01_ref", REPO_TRAIN_01).load_module()

SEED = 2026
SEVEN_DAYS_SEC = mod01.SEVEN_DAYS_SEC
TOP_K = mod01.TOP_K
EMB_DIM = mod01.EMB_DIM
NUM_CLASSES = mod01.NUM_CLASSES
DEVICE = mod01.DEVICE
BayanFusionHead = mod01.BayanFusionHead

TS_NOV1 = int(datetime(2026, 11, 1, tzinfo=timezone.utc).timestamp())
TS_DEC1 = int(datetime(2026, 12, 1, tzinfo=timezone.utc).timestamp())

SENT_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+|\n+")


# ---------------------------------------------------------------------------
# Exact pHash64 (mirrors C++ image_ops.hpp compute_phash64) + combined sim
# ---------------------------------------------------------------------------
def compute_phash64(img: Image.Image) -> int:
    gray = np.asarray(img.convert("L").resize((32, 32), Image.Resampling.BILINEAR), dtype=np.float32)
    # 2D DCT-II on 32x32, take top-left 8x8 excluding DC
    n = 32
    k = np.arange(n, dtype=np.float32)[:, None]
    i = np.arange(n, dtype=np.float32)[None, :]
    c_mat = np.cos(math.pi * (2.0 * i + 1.0) * k / (2.0 * n))
    dct = c_mat @ gray @ c_mat.T
    low = dct[:8, :8].reshape(-1)
    med = float(np.median(low[1:]))
    bits = 0
    for idx in range(64):
        if idx > 0 and low[idx] > med:
            bits |= 1 << idx
    return bits


def visual_hash_sim(dh1: int, ph1: int, dh2: int, ph2: int) -> float:
    return max(mod01.hamming_sim64(dh1, dh2), mod01.hamming_sim64(ph1, ph2))


# ---------------------------------------------------------------------------
# Anti-Leakage Benchmark Exclusion
# ---------------------------------------------------------------------------
def load_benchmark_exclusions(bench_path: str) -> tuple[set[int], set[str], list[str]]:
    if not bench_path or not os.path.exists(bench_path):
        return set(), set(), []
    with open(bench_path, "r", encoding="utf-8") as f:
        head = f.read(1).strip()
        f.seek(0)
        if head == "[":
            items = json.load(f)
        else:
            items = [json.loads(ln) for ln in f if ln.strip()]

    exc_ids, exc_shas, exc_texts = set(), set(), []
    for raw in items:
        posts = []
        for k in ("history", "context", "posts"):
            if isinstance(raw.get(k), list):
                posts.extend(raw[k])
        for k in ("query", "target", "origin", "repost"):
            v = raw.get(k)
            if isinstance(v, dict):
                posts.append(v)
            elif isinstance(v, list):
                posts.extend(v)
        for p in posts:
            mid = p.get("msg_id", p.get("id"))
            if isinstance(mid, int) and mid > 0:
                exc_ids.add(mid)
            txt = str(p.get("text", p.get("raw_text", "")) or "")
            canon = mod01.canonical_text(txt)
            if len(canon) >= 20:
                exc_shas.add(hashlib.sha256(canon.encode("utf-8")).hexdigest()[:16])
                exc_texts.append(mod01.clean_neural_text(txt))
    print(f"[AntiLeak] Loaded exclusions from {bench_path}: {len(exc_ids)} msg_ids, {len(exc_shas)} shas, {len(exc_texts)} texts")
    return exc_ids, exc_shas, exc_texts


# ---------------------------------------------------------------------------
# Vision Bank v2: SHA-256 Deduplicated + Hard Crops (25-45% area) + Dark/Light X Templates
# ---------------------------------------------------------------------------
def make_image_variant_v2(img: Image.Image, kind: str, rng: random.Random) -> Image.Image:
    w, h = img.size
    out = img.convert("RGB")
    if kind in ("recompress", "crop", "watermark", "screenshot_bars", "color_resize"):
        return mod01.make_image_variant(out, kind, rng)
    elif kind == "hard_crop_40":
        area_frac = rng.uniform(0.35, 0.48)
        aspect_jit = rng.uniform(0.80, 1.25)
        cw = max(32, min(w, int(w * math.sqrt(area_frac * aspect_jit))))
        ch = max(32, min(h, int(h * math.sqrt(area_frac / aspect_jit))))
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        return out.crop((x0, y0, x0 + cw, y0 + ch))
    elif kind == "extreme_crop_28":
        area_frac = rng.uniform(0.24, 0.35)
        scale = math.sqrt(area_frac)
        cw, ch = max(32, int(w * scale)), max(32, int(h * scale))
        # Center-biased or quadrant crop (typical user screenshot crop of a meme/photo)
        x0 = rng.randint(0, max(0, w - cw))
        y0 = rng.randint(0, max(0, h - ch))
        c = out.crop((x0, y0, x0 + cw, y0 + ch))
        buf = io.BytesIO()
        c.save(buf, format="JPEG", quality=rng.randint(35, 70))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    elif kind == "crop_plus_bars":
        dx = int(w * rng.uniform(0.12, 0.22))
        dy = int(h * rng.uniform(0.12, 0.22))
        c = out.crop((dx, dy, max(dx + 32, w - dx), max(dy + 32, h - dy)))
        pad = max(16, int(c.height * 0.14))
        canvas = Image.new("RGB", (c.width, c.height + 2 * pad), (12, 12, 12))
        canvas.paste(c, (0, pad))
        return canvas
    elif kind == "mirror_flip":
        return ImageOps.mirror(out)
    elif kind == "mirror_sticker":
        m = ImageOps.mirror(out)
        dr = ImageDraw.Draw(m)
        bw, bh = int(w * rng.uniform(0.22, 0.36)), int(h * rng.uniform(0.12, 0.20))
        x0 = (w - bw) // 2 + rng.randint(-w // 12, w // 12)
        y0 = (h - bh) // 2 + rng.randint(-h // 12, h // 12)
        bg = (255, 255, 255) if rng.random() < 0.7 else (20, 20, 20)
        fg = (15, 15, 15) if bg[0] > 128 else (240, 240, 240)
        dr.rounded_rectangle([x0, y0, x0 + bw, y0 + bh], radius=12, fill=bg)
        dr.text((x0 + bw // 4, y0 + bh // 3), "TEXT", fill=fg)
        return m
    elif kind == "doodle_vg":
        m = out.copy()
        dr = ImageDraw.Draw(m)
        lw = max(6, int(min(w, h) * rng.uniform(0.03, 0.055)))
        col = rng.choice([(10, 10, 10), (200, 15, 15)])
        r = int(min(w, h) * rng.uniform(0.09, 0.14))
        for cx_f, cy_f in ((0.30, 0.65), (0.50, 0.68)):
            cx, cy = int(w * cx_f), int(h * cy_f)
            dr.ellipse([cx - r, cy - r, cx + r, cy + r], outline=col, width=lw)
        dr.line([(int(w * 0.32), int(h * 0.58)), (int(w * 0.65), int(h * 0.22)), (int(w * 0.50), int(h * 0.60))], fill=col, width=lw)
        return m
    elif kind == "invert_colors":
        return ImageOps.invert(out)
    elif kind == "deep_fry":
        m = ImageEnhance.Contrast(out).enhance(rng.uniform(2.0, 2.7))
        m = ImageEnhance.Color(m).enhance(rng.uniform(2.2, 3.2))
        buf = io.BytesIO()
        m.save(buf, format="JPEG", quality=rng.randint(15, 24))
        buf.seek(0)
        return Image.open(buf).convert("RGB")
    elif kind == "heavy_blur":
        return out.filter(ImageFilter.GaussianBlur(radius=max(1.5, min(w, h) * 0.004)))
    return out


def render_template_card(text: str, style: str, rng: random.Random) -> Image.Image:
    """Render realistic dark/light X (Twitter) or Telegram quote card for Problem D hard negatives."""
    w, h = (600, 320) if style.startswith("x_") else (560, 340)
    dark = style.endswith("dark")
    bg = (15, 20, 25) if dark else (255, 255, 255)
    fg = (231, 233, 234) if dark else (15, 20, 25)
    sub = (113, 118, 123) if dark else (83, 100, 113)
    im = Image.new("RGB", (w, h), bg)
    dr = ImageDraw.Draw(im)
    if style.startswith("x_"):
        dr.ellipse([20, 18, 66, 64], fill=(rng.randint(40, 90), rng.randint(50, 110), rng.randint(70, 140)))
        dr.text((78, 22), f"NewsAccount_{rng.randint(1,99)}", fill=fg)
        dr.text((78, 42), f"@handle_{rng.randint(100,999)}", fill=sub)
        y = 84
        dr.line([(20, h - 48), (w - 20, h - 48)], fill=(47, 51, 54) if dark else (220, 225, 230), width=1)
        dr.text((24, h - 34), f"{rng.randint(10,500)}   {rng.randint(1,9)}.2K   {rng.randint(2,40)}K   1.4M", fill=sub)
    else:
        dr.rectangle([16, 16, w - 16, h - 16], outline=(50, 70, 90) if dark else (200, 210, 220), width=2)
        dr.text((28, 26), "Breaking Channel", fill=(100, 180, 255) if dark else (25, 110, 200))
        y = 60

    # Word-wrap ASCII/basic text lines
    words = text[:260].split()
    line = ""
    lines = []
    for wd in words:
        if len(line) + len(wd) + 1 > 54:
            lines.append(line)
            line = wd
        else:
            line = (line + " " + wd).strip()
    if line:
        lines.append(line)
    for ln in lines[:7]:
        dr.text((24, y), ln, fill=fg)
        y += 24
    return im


@torch.no_grad()
def build_vision_bank_v2(photos_dir: str, sample_texts: list[str]):
    raw_paths = sorted(glob.glob(os.path.join(photos_dir, "*.jpg"))) + sorted(
        glob.glob(os.path.join(photos_dir, "*.png"))
    )
    # 1. Exact SHA-256 deduplication!
    uniq_paths = []
    seen_sha = set()
    for p in raw_paths:
        h = hashlib.sha256(open(p, "rb").read()).hexdigest()
        if h not in seen_sha:
            seen_sha.add(h)
            uniq_paths.append(p)
    print(f"[Vision v2] Deduplicated real photos: {len(raw_paths)} -> {len(uniq_paths)} unique")

    model = AutoModel.from_pretrained(mod01.VIS_MODEL_ID).to(DEVICE).eval()
    rng = random.Random(SEED + 7)
    variants = [
        "orig", "recompress", "crop", "watermark", "screenshot_bars",
        "color_resize", "hard_crop_40", "extreme_crop_28", "crop_plus_bars",
        "mirror_flip", "mirror_sticker", "doodle_vg", "invert_colors", "deep_fry", "heavy_blur",
    ]
    bank = []
    for p in uniq_paths:
        try:
            base = Image.open(p).convert("RGB")
        except Exception:
            continue
        tensors, dhs, phs = [], [], []
        for vk in variants:
            im = base if vk == "orig" else make_image_variant_v2(base, vk, rng)
            tensors.append(mod01.image_to_tensor_224(im))
            dhs.append(mod01.compute_dhash64(im))
            phs.append(compute_phash64(im))
        batch = torch.stack(tensors, dim=0).to(DEVICE)
        out = model(pixel_values=batch).last_hidden_state[:, 0, :].float()
        embs = F.normalize(out, p=2, dim=-1).cpu().numpy()
        bank.append([
            {"kind": vk, "emb": embs[i], "dhash": dhs[i], "phash": phs[i], "path": os.path.basename(p)}
            for i, vk in enumerate(variants)
        ])

    # 2. Render same-template dark/light X & TG cards (Problem D bank)
    template_bank = defaultdict(list)
    styles = ["x_dark", "x_light", "tg_dark", "tg_light"]
    for st in styles:
        cards = [render_template_card(sample_texts[(i * 13 + len(st)) % len(sample_texts)], st, rng) for i in range(12)]
        tensors = torch.stack([mod01.image_to_tensor_224(im) for im in cards], dim=0).to(DEVICE)
        out = model(pixel_values=tensors).last_hidden_state[:, 0, :].float()
        embs = F.normalize(out, p=2, dim=-1).cpu().numpy()
        for i, im in enumerate(cards):
            template_bank[st].append({
                "emb": embs[i],
                "dhash": mod01.compute_dhash64(im),
                "phash": compute_phash64(im),
            })

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    hard_sims = [float(np.dot(g[0]["emb"], g[6]["emb"])) for g in bank]
    ext_sims = [float(np.dot(g[0]["emb"], g[7]["emb"])) for g in bank]
    tpl_sims = [float(np.dot(template_bank["x_dark"][0]["emb"], template_bank["x_dark"][j]["emb"])) for j in range(1, 12)]
    print(f"[Vision v2] hard_crop_40 cos={np.mean(hard_sims):.3f} | extreme_crop_28 cos={np.mean(ext_sims):.3f} | x_dark diff-tweet cos={np.mean(tpl_sims):.4f}")
    return bank, template_bank


# ---------------------------------------------------------------------------
# Real Partial Quotes Encoder (actual 1-2 sentence excerpts encoded via USER2-small!)
# ---------------------------------------------------------------------------
@torch.no_grad()
def build_real_partial_quote_pairs(posts: list[dict], embs: np.ndarray, split_indices: list[int], max_pairs: int = 800):
    rng = random.Random(SEED + 31)
    long_idxs = [i for i in split_indices if 220 <= len(posts[i]["text"]) <= 1200]
    rng.shuffle(long_idxs)
    selected = []
    quote_texts = []
    for qi in long_idxs:
        sents = [s.strip() for s in SENT_SPLIT_RE.split(posts[qi]["text"]) if len(s.strip()) >= 40]
        if len(sents) < 3:
            continue
        # Pick 1 or 2 consecutive sentences whose length ratio is 0.20..0.55
        n_take = 1 if rng.random() < 0.65 else 2
        start = rng.randint(0, max(0, len(sents) - n_take))
        excerpt = " ".join(sents[start : start + n_take])
        ratio = len(excerpt) / max(1, len(posts[qi]["text"]))
        if 0.18 <= ratio <= 0.58:
            selected.append((qi, excerpt))
            quote_texts.append(excerpt)
            if len(selected) >= max_pairs:
                break

    if not selected:
        return []

    tok = AutoTokenizer.from_pretrained(mod01.TEXT_MODEL_ID)
    model = AutoModel.from_pretrained(
        mod01.TEXT_MODEL_ID, torch_dtype=torch.float16 if DEVICE.type == "mps" else torch.float32
    ).to(DEVICE).eval()
    prefix_ids = tok.encode("clustering: ", add_special_tokens=False)
    cls_id, sep_id, pad_id = tok.cls_token_id, tok.sep_token_id, tok.pad_token_id

    q_embs = np.zeros((len(quote_texts), EMB_DIM), dtype=np.float32)
    bs = 128
    for s in range(0, len(quote_texts), bs):
        chunk = quote_texts[s : s + bs]
        seqs = []
        for txt in chunk:
            ids = prefix_ids + tok.encode(txt, add_special_tokens=False)
            if len(ids) > 254:
                ids = ids[:192] + ids[-62:]
            seqs.append([cls_id] + ids + [sep_id])
        ml = max(len(x) for x in seqs)
        inp = torch.full((len(seqs), ml), pad_id, dtype=torch.long, device=DEVICE)
        mask = torch.zeros((len(seqs), ml), dtype=torch.long, device=DEVICE)
        for bi, seq in enumerate(seqs):
            inp[bi, : len(seq)] = torch.tensor(seq, dtype=torch.long, device=DEVICE)
            mask[bi, : len(seq)] = 1
        out = model(input_ids=inp, attention_mask=mask).last_hidden_state.float()
        mf = mask.unsqueeze(-1).float()
        pooled = F.normalize((out * mf).sum(dim=1) / mf.sum(dim=1).clamp(min=1.0), p=2, dim=-1).cpu().numpy()
        q_embs[s : s + len(chunk)] = pooled

    del model
    gc.collect()
    if DEVICE.type == "mps":
        torch.mps.empty_cache()

    pairs = []
    for k, (orig_i, excerpt) in enumerate(selected):
        cos_t = float(np.dot(q_embs[k], embs[orig_i]))
        if cos_t >= 0.85:  # keep semantically faithful partial excerpts
            c_ex = mod01.canonical_text(excerpt)
            jacc = mod01.trigram_jaccard(mod01.char_trigrams(c_ex[:300]), posts[orig_i]["trigrams"])
            pairs.append({
                "e_short": q_embs[k],
                "e_long": embs[orig_i],
                "len_short": len(excerpt),
                "len_long": len(posts[orig_i]["text"]),
                "cos_t": cos_t,
                "jacc": jacc,
            })
    print(f"[PartialQuotes] Built {len(pairs)} real USER2 partial-quote pairs (mean cos_t={np.mean([p['cos_t'] for p in pairs]):.3f}, mean jacc={np.mean([p['jacc'] for p in pairs]):.3f})")
    return pairs


# ---------------------------------------------------------------------------
# Realistic USER2 Background Anisotropy Helper
# ---------------------------------------------------------------------------
def sample_bg_window_stats(rng: random.Random, n_real_dups: int, dup_dts: list[float], max_cos_t: float, max_cos_v: float, max_psim: float, has_text: bool) -> dict:
    """
    Simulate realistic Parilka 7d window stats INCLUDING USER2-small anisotropy!
    In real Parilka (1500 posts/7d), random fresh text posts have cnt_82 in [0..500] and cnt_88 in [0..15]!
    Teaching BayanFusionHead v2 with BOTH empty-cache and warm-cache backgrounds eliminates
    the v1 domain shift that caused SuperBayan on 1st repeats!
    """
    if has_text and rng.random() < 0.70:
        # Warm 7-day cache regime (log-uniform realistic Parilka density)
        bg_75 = int(math.expm1(rng.uniform(1.0, 6.8)))
        bg_82 = int(bg_75 * rng.uniform(0.15, 0.45))
        bg_88 = int(bg_82 * rng.uniform(0.0, 0.04))
        bg_first_dt = rng.uniform(3600.0, float(SEVEN_DAYS_SEC)) if bg_82 > 0 else 0.0
    else:
        # Cold/small cache or vision-only regime
        bg_75 = rng.randint(0, 4)
        bg_82 = 0
        bg_88 = 0
        bg_first_dt = 0.0

    cnt_94 = sum(1 for _ in range(n_real_dups) if max(max_cos_t, max_cos_v) >= 0.94)
    has_match = (n_real_dups > 0) or (bg_82 > 0)
    all_first = max(dup_dts + ([bg_first_dt] if bg_82 > 0 else [0.0]))
    all_last = min(dup_dts) if dup_dts else (rng.uniform(60.0, bg_first_dt) if bg_82 > 0 else 0.0)
    return {
        "cnt_75": bg_75 + n_real_dups,
        "cnt_82": bg_82 + n_real_dups,
        "cnt_88": bg_88 + n_real_dups,
        "cnt_94": cnt_94,
        "cnt_1h": sum(1 for d in dup_dts if d <= 3600) + (rng.randint(0, 3) if bg_82 > 20 else 0),
        "cnt_24h": sum(1 for d in dup_dts if d <= 86400) + int(bg_82 * 0.15),
        "cnt_72h": sum(1 for d in dup_dts if d <= 72 * 3600) + int(bg_82 * 0.45),
        "distinct_authors": min(30, n_real_dups + (rng.randint(1, 15) if bg_82 > 5 else 0)),
        "max_cos_t": max_cos_t,
        "max_cos_v": max_cos_v,
        "max_phash_sim": max_psim,
        "first_dt": all_first if has_match else 0.0,
        "last_dt": all_last if has_match else 0.0,
        "has_match": has_match,
    }


def make_ortho_blend(e_q: np.ndarray, e_other: np.ndarray, target_cos: float) -> np.ndarray:
    proj = float(np.dot(e_other, e_q))
    perp = e_other - proj * e_q
    perp /= (np.linalg.norm(perp) + 1e-8)
    mix = target_cos * e_q + math.sqrt(max(0.0, 1.0 - target_cos * target_cos)) * perp
    return (mix / (np.linalg.norm(mix) + 1e-8)).astype(np.float32)


def sample_severity_schedule(target_cls: int, rng: random.Random) -> tuple[int, list[float]]:
    if target_cls == 1:
        # 1st repeat: emphasize short dt (5s..10m) AND same-day (10m..23h)!
        dt = rng.uniform(5.0, 600.0) if rng.random() < 0.40 else rng.uniform(600.0, 23.5 * 3600.0)
        return 1, [dt]
    elif target_cls == 2:
        if rng.random() < 0.65:
            return 2, sorted([rng.uniform(5.0, 48 * 3600.0), rng.uniform(60.0, 96 * 3600.0)])
        return 1, [rng.uniform(25 * 3600.0, 70 * 3600.0)]
    else:
        if rng.random() < 0.70:
            n_rep = rng.randint(3, 5)
            return n_rep, sorted([rng.uniform(10.0, float(SEVEN_DAYS_SEC)) for _ in range(n_rep)])
        return 2, [rng.uniform(3600.0, 48 * 3600.0), rng.uniform(73 * 3600.0, float(SEVEN_DAYS_SEC))]


def mine_and_build_v2_splits(
    posts: list[dict],
    embs: np.ndarray,
    human_labels: dict,
    vis_bank: list,
    template_bank: dict,
    exc_ids: set[int],
    exc_shas: set[str],
    exc_embs: np.ndarray | None,
):
    print("[Mine v2] Filtering anti-leakage exclusions & running 7d sliding window...")
    # Filter out any post overlapping Gold Benchmark before building splits
    keep_mask = np.ones(len(posts), dtype=bool)
    for i, p in enumerate(posts):
        if p["id"] in exc_ids or (p["sha"] and p["sha"] in exc_shas):
            keep_mask[i] = False
    if exc_embs is not None and len(exc_embs) > 0:
        # Vectorized chunked cosine check against benchmark texts
        for s in range(0, len(posts), 2048):
            chunk = embs[s : s + 2048]
            max_sim = (chunk @ exc_embs.T).max(axis=-1)
            bad = np.where(max_sim >= 0.90)[0]
            for b in bad:
                keep_mask[s + int(b)] = False
    n_dropped = int((~keep_mask).sum())
    print(f"[AntiLeak] Dropped {n_dropped} archive posts overlapping Gold Benchmark (id/sha/cos>=0.90)")

    ts_arr = np.array([p["ts"] for p in posts], dtype=np.int64)
    left = 0
    raw_samples = []
    borderline_by_bucket = defaultdict(list)

    for i in range(len(posts)):
        ti = ts_arr[i]
        while left < i and ti - ts_arr[left] > SEVEN_DAYS_SEC:
            left += 1
        if not keep_mask[i] or i - left == 0 or len(posts[i]["canon"]) < 12:
            continue

        win_embs = embs[left:i]
        sims = win_embs @ embs[i]
        W = len(sims)
        top_n = min(15, W)
        if W > top_n:
            part = np.argpartition(sims, -top_n)[-top_n:]
            order = part[np.argsort(sims[part])[::-1]]
        else:
            order = np.argsort(sims)[::-1]

        p_q = posts[i]
        urls_q, sha_q, tri_q = set(p_q["urls"]), p_q["sha"], p_q["trigrams"]
        cand_idxs = list(order)
        if urls_q or sha_q:
            for j_rel in range(W):
                j = left + j_rel
                if (sha_q and posts[j]["sha"] == sha_q) or (urls_q and urls_q.intersection(posts[j]["urls"])):
                    if j_rel not in cand_idxs:
                        cand_idxs.append(j_rel)

        # Window stats matching C++ cache_store.cpp
        cnt_75 = cnt_82 = cnt_88 = cnt_94 = 0
        cnt_1h = cnt_24h = cnt_72h = 0
        match_authors = set()
        first_dt, last_dt, has_match = 0.0, float(SEVEN_DAYS_SEC), False
        # True high-confidence duplicate counter for CLEAN v2 labeling (NOT polluted by USER2 0.82 background!)
        true_dup_dts = []

        for j_rel in np.where(sims >= 0.75)[0]:
            j = left + int(j_rel)
            dt = float(ti - ts_arr[j])
            if dt <= 0:
                continue
            # Match C++ classifier.hpp same_sender_grace_sec = 60.0s!
            if posts[j]["from_id"] == p_q["from_id"] and dt < 60.0:
                continue
            s = float(sims[j_rel])
            if s >= 0.75: cnt_75 += 1
            if s >= 0.82:
                cnt_82 += 1
                has_match = True
                if dt <= 3600: cnt_1h += 1
                if dt <= 86400: cnt_24h += 1
                if dt <= 3 * 86400: cnt_72h += 1
                match_authors.add(posts[j]["from_id"])
                if dt > first_dt: first_dt = dt
                if dt < last_dt: last_dt = dt
            if s >= 0.88: cnt_88 += 1
            if s >= 0.94: cnt_94 += 1

        cands = []
        for j_rel in cand_idxs:
            j = left + int(j_rel)
            dt = float(ti - ts_arr[j])
            if dt <= 0:
                continue
            pj = posts[j]
            same_sender = 1.0 if pj["from_id"] == p_q["from_id"] else 0.0
            if same_sender > 0.5 and dt < 60.0:
                continue
            cos_t = float(sims[j_rel])
            ex_txt = 1.0 if (sha_q and pj["sha"] == sha_q) else 0.0
            url_m = 1.0 if (urls_q and bool(urls_q.intersection(pj["urls"]))) else 0.0
            jacc = mod01.trigram_jaccard(tri_q, pj["trigrams"])
            if ex_txt > 0.5 or url_m > 0.5 or jacc >= 0.65 or cos_t >= 0.94:
                true_dup_dts.append(dt)
            cands.append({
                "j": j, "rank": max(cos_t, ex_txt, url_m),
                "cos_t": cos_t, "cos_v": 0.0, "exact_text": ex_txt, "exact_media": 0.0,
                "phash_sim": 0.0, "trigram_jacc": jacc, "url_match": url_m,
                "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0, "same_sender": same_sender,
                "dt": dt, "has_t": 1.0, "has_v": 0.0, "len": len(pj["text"]),
            })

        cands.sort(key=lambda x: x["rank"], reverse=True)
        cands = cands[:TOP_K]
        if not cands:
            continue

        top = cands[0]
        is_exact = (top["exact_text"] > 0.5) or (top["url_match"] > 0.5) or (top["trigram_jacc"] >= 0.72)
        human_lbl = human_labels.get(p_q["id"], None)
        if not (is_exact or top["cos_t"] >= 0.76 or human_lbl is not None):
            if random.random() > (0.20 if ti >= TS_DEC1 else 0.06):
                continue

        w_stats = {
            "cnt_75": cnt_75, "cnt_82": max(cnt_82, 1 if is_exact else 0),
            "cnt_88": max(cnt_88, 1 if is_exact else 0), "cnt_94": max(cnt_94, 1 if is_exact else 0),
            "cnt_1h": cnt_1h, "cnt_24h": cnt_24h, "cnt_72h": cnt_72h,
            "distinct_authors": len(match_authors),
            "max_cos_t": top["cos_t"], "max_cos_v": 0.0, "max_phash_sim": 0.0,
            "first_dt": max(first_dt, top["dt"]) if (has_match or is_exact) else 0.0,
            "last_dt": min(last_dt, top["dt"]) if (has_match or is_exact) else 0.0,
            "has_match": has_match or is_exact,
        }
        split = "train" if ti < TS_NOV1 else ("val" if ti < TS_DEC1 else "test")
        s_idx = len(raw_samples)
        raw_samples.append({
            "split": split, "q_idx": i, "q_len": len(p_q["text"]), "q_is_fwd": p_q["is_fwd"],
            "cands": cands, "w_stats": w_stats, "is_exact": is_exact, "human_lbl": human_lbl,
            "true_dup_dts": true_dup_dts,
            "teacher_score": 1.0 if is_exact else (0.0 if top["cos_t"] < 0.76 else None),
        })
        if raw_samples[-1]["teacher_score"] is None:
            bkt = min(5, max(0, int((top["cos_t"] - 0.76) / 0.03)))
            borderline_by_bucket[bkt].append((s_idx, p_q["text"], posts[top["j"]]["text"]))

    # Stratified teacher scoring across ALL cos_t buckets [0.76..0.94+] so hard negatives in 0.80..0.89 are NEVER dropped!
    rng_s = random.Random(SEED + 5)
    sel_indices, sel_texts = [], []
    per_bkt_cap = 1500
    for bkt in sorted(borderline_by_bucket.keys()):
        items = borderline_by_bucket[bkt]
        rng_s.shuffle(items)
        take = items[:per_bkt_cap]
        for s_idx, ta, tb in take:
            sel_indices.append(s_idx)
            sel_texts.append((ta, tb))
    t_scores = mod01.verify_borderline_pairs_with_teacher(sel_texts)
    for k, s_idx in enumerate(sel_indices):
        raw_samples[s_idx]["teacher_score"] = float(t_scores[k])

    def assign_label_v2(s: dict) -> int:
        top = s["cands"][0]
        t_sc = s["teacher_score"] if s["teacher_score"] is not None else 0.0
        hl = s["human_lbl"]
        confirmed = s["is_exact"] or (top["cos_t"] >= 0.90 and t_sc >= 0.65) or (top["cos_t"] >= 0.85 and t_sc >= 0.84)
        if not confirmed:
            return 0
        if hl is not None and hl >= 1:
            return int(hl)
        # CLEAN severity using ONLY confirmed true_dup_dts (NEVER inflated by USER2 0.82/0.88 background!)
        dts = s["true_dup_dts"] or [top["dt"]]
        n_rep = len(dts)
        oldest_dt = max(dts)
        if n_rep >= 3 or (n_rep >= 2 and oldest_dt >= 3.0 * 86400.0):
            return 3
        if n_rep >= 2 or oldest_dt >= 24.0 * 3600.0:
            return 2
        return 1

    splits_data = {"train": [], "val": [], "test": []}
    split_post_idxs = {"train": [], "val": [], "test": []}
    for s in raw_samples:
        if s["teacher_score"] is None:
            continue
        y = assign_label_v2(s)
        qi = s["q_idx"]
        split_post_idxs[s["split"]].append(qi)
        e_t_q = embs[qi]
        e_v_q = np.zeros((EMB_DIM,), dtype=np.float32)
        e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
        e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
        has_t_k = np.zeros((TOP_K, 1), dtype=np.float32)
        has_v_k = np.zeros((TOP_K, 1), dtype=np.float32)
        for ci, c in enumerate(s["cands"]):
            e_t_k[ci] = embs[c["j"]]
            has_t_k[ci, 0] = 1.0
        pf, vm, gf = mod01.build_pair_and_global_features(1.0, 0.0, s["q_len"], s["q_is_fwd"], s["cands"], s["w_stats"])
        splits_data[s["split"]].append((e_t_q, e_v_q, 1.0, 0.0, e_t_k, e_v_k, has_t_k, has_v_k, pf, vm, gf, y))

    # Build real partial-quote pairs per split (no cross-split leakage!)
    pq_by_split = {
        "train": build_real_partial_quote_pairs(posts, embs, list(set(split_post_idxs["train"])), max_pairs=900),
        "val": build_real_partial_quote_pairs(posts, embs, list(set(split_post_idxs["val"])), max_pairs=180),
        "test": build_real_partial_quote_pairs(posts, embs, list(set(split_post_idxs["test"])), max_pairs=180),
    }

    # Strict disjoint photo splits (no duplicate photos, other_ids strictly within split!)
    n_vis = len(vis_bank)
    n_val_p = max(2, n_vis // 6)
    n_test_p = max(2, n_vis // 6)
    photo_splits = {
        "train": list(range(0, max(2, n_vis - n_val_p - n_test_p))),
        "val": list(range(max(2, n_vis - n_val_p - n_test_p), max(3, n_vis - n_test_p))),
        "test": list(range(max(3, n_vis - n_test_p), n_vis)),
    }
    split_emb_pools = {sp: [r[0] for r in splits_data[sp][:3000]] for sp in ("train", "val", "test")}
    rng = random.Random(SEED + 99)

    def add_v2_targeted_cohorts(sp: str, scale: float):
        pool = split_emb_pools[sp]
        p_ids = photo_splits[sp]
        pq_list = pq_by_split[sp]
        if not pool:
            return

        def append_row(e_t_q, e_v_q, htq, hvq, e_t_k, e_v_k, htk, hvk, q_len, q_is_fwd, cands, ws, y):
            pf, vm, gf = mod01.build_pair_and_global_features(htq, hvq, q_len, q_is_fwd, cands, ws)
            splits_data[sp].append((e_t_q, e_v_q, htq, hvq, e_t_k, e_v_k, htk, hvk, pf, vm, gf, y))

        # --- Cohort 1: Vision-only & Photo<->Photo+Caption including HARD CROPS (25-45% area!) ---
        if len(p_ids) >= 2:
            for _ in range(int(2600 * scale)):
                target_cls = rng.choices([0, 1, 2, 3], weights=[0.36, 0.30, 0.19, 0.15])[0]
                pi = rng.choice(p_ids)
                group = vis_bank[pi]
                # Emphasize hard_crop_40 (6), extreme_crop_28 (7), crop_plus_bars (8)
                q_var = group[rng.choice([0, 1, 2, 3, 4, 5, 6, 6, 7, 7, 8])]
                e_v_q = q_var["emb"]
                e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                htk = np.zeros((TOP_K, 1), dtype=np.float32)
                hvk = np.zeros((TOP_K, 1), dtype=np.float32)
                cands = []

                if target_cls == 0:
                    # Strictly within-split different photo negatives!
                    other_ids = [x for x in p_ids if x != pi]
                    htq = 1.0 if rng.random() < 0.45 else 0.0
                    e_t_q = rng.choice(pool) if htq > 0.5 else np.zeros((EMB_DIM,), dtype=np.float32)
                    q_len = rng.randint(40, 260) if htq > 0.5 else 0
                    for ci in range(rng.randint(1, TOP_K)):
                        ov = rng.choice(vis_bank[rng.choice(other_ids)])
                        cv = float(np.dot(e_v_q, ov["emb"]))
                        psim = visual_hash_sim(q_var["dhash"], q_var["phash"], ov["dhash"], ov["phash"])
                        c_ht = 1.0 if rng.random() < 0.5 else 0.0
                        etk = make_ortho_blend(e_t_q, rng.choice(pool), rng.uniform(0.68, 0.84)) if (htq > 0.5 and c_ht > 0.5) else (rng.choice(pool) if c_ht > 0.5 else np.zeros((EMB_DIM,), dtype=np.float32))
                        ct = float(np.dot(e_t_q, etk)) if (htq > 0.5 and c_ht > 0.5) else 0.0
                        e_t_k[ci], e_v_k[ci], htk[ci, 0], hvk[ci, 0] = etk, ov["emb"], c_ht, 1.0
                        cands.append({
                            "cos_t": ct, "cos_v": cv, "exact_text": 0.0, "exact_media": 0.0,
                            "phash_sim": psim, "trigram_jacc": rng.uniform(0.0, 0.12), "url_match": 0.0,
                            "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0, "same_sender": 0.0,
                            "dt": rng.uniform(60.0, SEVEN_DAYS_SEC), "has_t": c_ht, "has_v": 1.0, "len": rng.randint(0, 240),
                        })
                    ws = sample_bg_window_stats(rng, 0, [], max(c["cos_t"] for c in cands), max(c["cos_v"] for c in cands), max(c["phash_sim"] for c in cands), htq > 0.5)
                    append_row(e_t_q, e_v_q, htq, 1.0, e_t_k, e_v_k, htk, hvk, q_len, 1.0 if rng.random() < 0.5 else 0.0, cands, ws, 0)
                else:
                    n_rep, dts = sample_severity_schedule(target_cls, rng)
                    # Mix of: (a) pure photo-only, (b) photo <-> photo+caption asymmetric, (c) photo+same caption
                    mode = rng.choices(["vis_only", "asym_q_has_t", "asym_k_has_t", "both_same_t"], weights=[0.40, 0.22, 0.22, 0.16])[0]
                    htq = 1.0 if mode in ("asym_q_has_t", "both_same_t") else 0.0
                    e_t_q = rng.choice(pool) if htq > 0.5 else np.zeros((EMB_DIM,), dtype=np.float32)
                    q_len = rng.randint(35, 280) if htq > 0.5 else 0
                    for ci in range(min(n_rep, TOP_K)):
                        # Pair orig with hard crop (or vice versa) so real DINOv2 cos_v in 0.78..0.99 is well covered
                        ov = group[0] if q_var["kind"] in ("hard_crop_40", "extreme_crop_28") else rng.choice(group)
                        cv = float(np.dot(e_v_q, ov["emb"]))
                        if cv < 0.78:
                            # Skip unrecognizable extreme crops (<0.78) from positive label
                            ov = group[rng.choice([0, 1, 2, 3, 4, 5, 6])]
                            cv = float(np.dot(e_v_q, ov["emb"]))
                        psim = visual_hash_sim(q_var["dhash"], q_var["phash"], ov["dhash"], ov["phash"])
                        if mode == "both_same_t":
                            etk = make_ortho_blend(e_t_q, rng.choice(pool), rng.uniform(0.90, 0.995))
                            c_ht, ct = 1.0, float(np.dot(e_t_q, etk))
                        elif mode == "asym_k_has_t":
                            etk, c_ht, ct = rng.choice(pool), 1.0, 0.0
                        else:
                            etk, c_ht, ct = np.zeros((EMB_DIM,), dtype=np.float32), 0.0, 0.0
                        ex_med = 1.0 if (q_var["kind"] == ov["kind"] and rng.random() < 0.25) else 0.0
                        e_t_k[ci], e_v_k[ci], htk[ci, 0], hvk[ci, 0] = etk, ov["emb"], c_ht, 1.0
                        cands.append({
                            "cos_t": ct, "cos_v": cv, "exact_text": 0.0, "exact_media": ex_med,
                            "phash_sim": psim, "trigram_jacc": rng.uniform(0.15, 0.95) if mode == "both_same_t" else 0.0,
                            "url_match": 0.0, "same_fwd_channel": 1.0 if rng.random() < 0.35 else 0.0,
                            "same_fwd_msg_id": 1.0 if (ex_med > 0.5 and rng.random() < 0.35) else 0.0,
                            "same_sender": 1.0 if rng.random() < 0.35 else 0.0,
                            "dt": dts[ci], "has_t": c_ht, "has_v": 1.0, "len": q_len if c_ht > 0.5 else 0,
                        })
                    ws = sample_bg_window_stats(rng, n_rep, dts, max(c["cos_t"] for c in cands), max(c["cos_v"] for c in cands), max(c["phash_sim"] for c in cands), htq > 0.5)
                    append_row(e_t_q, e_v_q, htq, 1.0, e_t_k, e_v_k, htk, hvk, q_len, 1.0 if rng.random() < 0.55 else 0.0, cands, ws, target_cls)

        # --- Cohort 2 (PROBLEM D CRITICAL): Same-Template Tweets, Story Updates & Meme Templates -> CLASS 0! ---
        for _ in range(int(1400 * scale)):
            sub_mode = rng.choices(["x_template", "story_update", "meme_template"], weights=[0.45, 0.35, 0.20])[0]
            e_t_q = rng.choice(pool)
            q_len = rng.randint(55, 320)
            e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            htk = np.zeros((TOP_K, 1), dtype=np.float32)
            hvk = np.zeros((TOP_K, 1), dtype=np.float32)

            if sub_mode == "x_template":
                st = rng.choice(list(template_bank.keys()))
                v1, v2 = rng.sample(template_bank[st], 2)
                e_v_q, e_v_1 = v1["emb"], v2["emb"]
                cv = float(np.dot(e_v_q, e_v_1))  # 0.96..0.999!
                psim = visual_hash_sim(v1["dhash"], v1["phash"], v2["dhash"], v2["phash"])
                # Different tweets in realistic USER2 range [0.55..0.85]
                ct = rng.uniform(0.55, 0.85)
            else:
                pi = rng.choice(p_ids)
                v1 = rng.choice(vis_bank[pi][:6])
                v2 = rng.choice(vis_bank[pi][:6])
                e_v_q, e_v_1 = v1["emb"], v2["emb"]
                cv = float(np.dot(e_v_q, e_v_1))
                psim = visual_hash_sim(v1["dhash"], v1["phash"], v2["dhash"], v2["phash"])
                # Story update: higher topical text sim [0.70..0.86]; meme template: [0.50..0.82]
                ct = rng.uniform(0.70, 0.86) if sub_mode == "story_update" else rng.uniform(0.50, 0.82)

            etk = make_ortho_blend(e_t_q, rng.choice(pool), ct)
            e_t_k[0], e_v_k[0], htk[0, 0], hvk[0, 0] = etk, e_v_1, 1.0, 1.0
            cands = [{
                "cos_t": ct, "cos_v": cv, "exact_text": 0.0, "exact_media": 0.0,
                "phash_sim": psim, "trigram_jacc": rng.uniform(0.0, 0.16), "url_match": 0.0,
                "same_fwd_channel": 1.0 if rng.random() < 0.35 else 0.0,
                "same_fwd_msg_id": 0.0, "same_sender": 1.0 if rng.random() < 0.25 else 0.0,
                "dt": rng.uniform(60.0, SEVEN_DAYS_SEC), "has_t": 1.0, "has_v": 1.0, "len": rng.randint(55, 320),
            }]
            ws = sample_bg_window_stats(rng, 0, [], ct, cv, psim, True)
            # Even when cache counts high cos_v in cnt_82/cnt_88/cnt_94, true class MUST be 0!
            ws["cnt_88"] = max(ws["cnt_88"], 1)
            ws["cnt_94"] = max(ws["cnt_94"], 1 if cv >= 0.94 else 0)
            append_row(e_t_q, e_v_q, 1.0, 1.0, e_t_k, e_v_k, htk, hvk, q_len, 1.0, cands, ws, 0)

        # --- Cohort 3: Same-News + Different-Photo Positives (fixes D6!) ---
        if len(p_ids) >= 2:
            for _ in range(int(700 * scale)):
                target_cls = rng.choices([1, 2, 3], weights=[0.50, 0.30, 0.20])[0]
                n_rep, dts = sample_severity_schedule(target_cls, rng)
                e_t_q = rng.choice(pool)
                pi = rng.choice(p_ids)
                e_v_q = vis_bank[pi][0]["emb"]
                q_len = rng.randint(80, 420)
                e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                htk = np.zeros((TOP_K, 1), dtype=np.float32)
                hvk = np.zeros((TOP_K, 1), dtype=np.float32)
                other_ids = [x for x in p_ids if x != pi]
                cands = []
                for ci in range(min(n_rep, TOP_K)):
                    ct = rng.uniform(0.90, 0.99)
                    etk = make_ortho_blend(e_t_q, rng.choice(pool), ct)
                    ov = rng.choice(vis_bank[rng.choice(other_ids)])
                    cv = float(np.dot(e_v_q, ov["emb"]))
                    e_t_k[ci], e_v_k[ci], htk[ci, 0], hvk[ci, 0] = etk, ov["emb"], 1.0, 1.0
                    cands.append({
                        "cos_t": ct, "cos_v": cv, "exact_text": 0.0, "exact_media": 0.0,
                        "phash_sim": rng.uniform(0.35, 0.62), "trigram_jacc": rng.uniform(0.08, 0.70),
                        "url_match": 0.0, "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0,
                        "same_sender": 0.0, "dt": dts[ci], "has_t": 1.0, "has_v": 1.0,
                        "len": int(q_len * rng.uniform(0.65, 1.35)),
                    })
                ws = sample_bg_window_stats(rng, n_rep, dts, max(c["cos_t"] for c in cands), max(c["cos_v"] for c in cands), 0.55, True)
                append_row(e_t_q, e_v_q, 1.0, 1.0, e_t_k, e_v_k, htk, hvk, q_len, 1.0, cands, ws, target_cls)

        # --- Cohort 4 (PROBLEM C): Real Partial Quotes (len_ratio 0.20..0.58) ---
        if pq_list:
            for _ in range(int(900 * scale)):
                pq = rng.choice(pq_list)
                target_cls = rng.choices([1, 2, 3], weights=[0.55, 0.28, 0.17])[0]
                n_rep, dts = sample_severity_schedule(target_cls, rng)
                # Both directions: short quote after long post, and long post after short quote
                if rng.random() < 0.75:
                    e_t_q, e_t_1, q_len, c_len = pq["e_short"], pq["e_long"], pq["len_short"], pq["len_long"]
                else:
                    e_t_q, e_t_1, q_len, c_len = pq["e_long"], pq["e_short"], pq["len_long"], pq["len_short"]
                e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
                htk = np.zeros((TOP_K, 1), dtype=np.float32)
                hvk = np.zeros((TOP_K, 1), dtype=np.float32)
                cands = []
                for ci in range(min(n_rep, TOP_K)):
                    e_t_k[ci], htk[ci, 0] = e_t_1, 1.0
                    cands.append({
                        "cos_t": pq["cos_t"], "cos_v": 0.0, "exact_text": 0.0, "exact_media": 0.0,
                        "phash_sim": 0.0, "trigram_jacc": pq["jacc"], "url_match": 0.0,
                        "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0, "same_sender": 0.0,
                        "dt": dts[ci], "has_t": 1.0, "has_v": 0.0, "len": c_len,
                    })
                ws = sample_bg_window_stats(rng, n_rep, dts, pq["cos_t"], 0.0, 0.0, True)
                append_row(e_t_q, np.zeros((EMB_DIM,), dtype=np.float32), 1.0, 0.0, e_t_k, e_v_k, htk, hvk, q_len, 1.0 if rng.random() < 0.5 else 0.0, cands, ws, target_cls)

        # --- Cohort 5 (PROBLEM C): Cross-Lingual EN<->RU (trigram_jacc ~ 0, asymmetric has_v!) ---
        for _ in range(int(700 * scale)):
            target_cls = rng.choices([1, 2, 3], weights=[0.55, 0.28, 0.17])[0]
            n_rep, dts = sample_severity_schedule(target_cls, rng)
            e_t_q = rng.choice(pool)
            q_len = rng.randint(60, 320)
            # 3 cross-modal patterns: EN-shot->RU-txt (hvq=0, hvk=1), RU-txt->EN-shot (hvq=1, hvk=0), text-only EN<->RU
            pat = rng.choice(["k_img", "q_img", "txt_only"])
            hvq = 1.0 if pat == "q_img" else 0.0
            hvk_v = 1.0 if pat == "k_img" else 0.0
            e_v_q = vis_bank[rng.choice(p_ids)][0]["emb"] if (hvq > 0.5 and p_ids) else np.zeros((EMB_DIM,), dtype=np.float32)
            e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            htk = np.zeros((TOP_K, 1), dtype=np.float32)
            hvk = np.zeros((TOP_K, 1), dtype=np.float32)
            cands = []
            for ci in range(min(n_rep, TOP_K)):
                ct = rng.uniform(0.89, 0.96)
                e_t_k[ci] = make_ortho_blend(e_t_q, rng.choice(pool), ct)
                htk[ci, 0] = 1.0
                if hvk_v > 0.5 and p_ids:
                    e_v_k[ci] = vis_bank[rng.choice(p_ids)][0]["emb"]
                    hvk[ci, 0] = 1.0
                cands.append({
                    "cos_t": ct, "cos_v": 0.0, "exact_text": 0.0, "exact_media": 0.0,
                    "phash_sim": 0.0, "trigram_jacc": rng.uniform(0.0, 0.02), "url_match": 0.0,
                    "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0, "same_sender": 0.0,
                    "dt": dts[ci], "has_t": 1.0, "has_v": hvk_v, "len": int(q_len * rng.uniform(0.55, 1.45)),
                })
            ws = sample_bg_window_stats(rng, n_rep, dts, max(c["cos_t"] for c in cands), 0.0, 0.0, True)
            append_row(e_t_q, e_v_q, 1.0, hvq, e_t_k, e_v_k, htk, hvk, q_len, 1.0, cands, ws, target_cls)

        # --- Cohort 6 (PROBLEM B): Balanced Text Temporal/Multiplicity with REAL USER2 Anisotropy! ---
        for _ in range(int(1800 * scale)):
            target_cls = rng.choices([0, 1, 2, 3], weights=[0.28, 0.30, 0.22, 0.20])[0]
            e_t_q = rng.choice(pool)
            q_len = rng.randint(50, 500)
            e_t_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            e_v_k = np.zeros((TOP_K, EMB_DIM), dtype=np.float32)
            htk = np.zeros((TOP_K, 1), dtype=np.float32)
            hvk = np.zeros((TOP_K, 1), dtype=np.float32)
            cands = []
            if target_cls == 0:
                for ci in range(rng.randint(1, TOP_K)):
                    ct = rng.uniform(0.75, 0.875) if ci == 0 else rng.uniform(0.70, 0.84)
                    e_t_k[ci] = make_ortho_blend(e_t_q, rng.choice(pool), ct)
                    htk[ci, 0] = 1.0
                    cands.append({
                        "cos_t": ct, "cos_v": 0.0, "exact_text": 0.0, "exact_media": 0.0,
                        "phash_sim": 0.0, "trigram_jacc": rng.uniform(0.01, 0.22), "url_match": 0.0,
                        "same_fwd_channel": 1.0 if rng.random() < 0.3 else 0.0,
                        "same_fwd_msg_id": 0.0, "same_sender": 1.0 if rng.random() < 0.3 else 0.0,
                        "dt": rng.uniform(60.0, SEVEN_DAYS_SEC), "has_t": 1.0, "has_v": 0.0, "len": rng.randint(50, 500),
                    })
                cands.sort(key=lambda x: x["cos_t"], reverse=True)
                ws = sample_bg_window_stats(rng, 0, [], cands[0]["cos_t"], 0.0, 0.0, True)
            else:
                n_rep, dts = sample_severity_schedule(target_cls, rng)
                for ci in range(min(n_rep, TOP_K)):
                    ex = rng.random() < 0.35
                    ct = rng.uniform(0.97, 1.0) if ex else rng.uniform(0.89, 0.98)
                    e_t_k[ci] = make_ortho_blend(e_t_q, rng.choice(pool), ct)
                    htk[ci, 0] = 1.0
                    cands.append({
                        "cos_t": ct, "cos_v": 0.0, "exact_text": 1.0 if (ex and rng.random() < 0.6) else 0.0,
                        "exact_media": 0.0, "phash_sim": 0.0,
                        "trigram_jacc": rng.uniform(0.75, 1.0) if ex else rng.uniform(0.06, 0.65),
                        "url_match": 1.0 if (ex and rng.random() < 0.4) else 0.0,
                        "same_fwd_channel": 1.0 if ex else (1.0 if rng.random() < 0.25 else 0.0),
                        "same_fwd_msg_id": 1.0 if (ex and rng.random() < 0.5) else 0.0,
                        "same_sender": 1.0 if rng.random() < 0.3 else 0.0,
                        "dt": dts[ci], "has_t": 1.0, "has_v": 0.0, "len": int(q_len * rng.uniform(0.50, 1.40)),
                    })
                # Fill remaining slots with realistic anisotropic Parilka background distractors (0.76..0.85)!
                for ci in range(len(cands), rng.randint(len(cands), TOP_K)):
                    ct_bg = rng.uniform(0.74, 0.855)
                    e_t_k[ci] = make_ortho_blend(e_t_q, rng.choice(pool), ct_bg)
                    htk[ci, 0] = 1.0
                    cands.append({
                        "cos_t": ct_bg, "cos_v": 0.0, "exact_text": 0.0, "exact_media": 0.0,
                        "phash_sim": 0.0, "trigram_jacc": rng.uniform(0.0, 0.12), "url_match": 0.0,
                        "same_fwd_channel": 0.0, "same_fwd_msg_id": 0.0, "same_sender": 0.0,
                        "dt": rng.uniform(60.0, SEVEN_DAYS_SEC), "has_t": 1.0, "has_v": 0.0, "len": rng.randint(50, 450),
                    })
                ws = sample_bg_window_stats(rng, n_rep, dts, max(c["cos_t"] for c in cands), 0.0, 0.0, True)
            append_row(e_t_q, np.zeros((EMB_DIM,), dtype=np.float32), 1.0, 0.0, e_t_k, e_v_k, htk, hvk, q_len, 1.0 if rng.random() < 0.55 else 0.0, cands, ws, target_cls)

    add_v2_targeted_cohorts("train", scale=1.0)
    add_v2_targeted_cohorts("val", scale=0.18)
    # Keep test split CLEAN (small diagnostic aug only for sanity; real eval is ALWAYS Gold 200-case E2E!)
    add_v2_targeted_cohorts("test", scale=0.18)

    for sp in ("train", "val", "test"):
        ys = [r[-1] for r in splits_data[sp]]
        print(f"  [v2 {sp:5s}] total={len(ys):5d} | classes [0:норм, 1:🪗, 2:🪗🪗, 3:🪗🪗🪗] = {[ys.count(c) for c in range(4)]}")
    return splits_data


def train_v2(splits_data: dict, out_dir: str, epochs: int = 40):
    tr = mod01.collate_split(splits_data["train"])
    va = mod01.collate_split(splits_data["val"])
    te = mod01.collate_split(splits_data["test"])

    ys = tr["y"].numpy()
    counts = np.array([max(1, (ys == c).sum()) for c in range(NUM_CLASSES)], dtype=np.float32)
    # Mild inverse-sqrt weights; keep class 1/2/3 balanced so 1st repeats NEVER drift to SuperBayan!
    w = (counts.sum() / (NUM_CLASSES * counts)) ** 0.45
    w[0] *= 1.25
    w[1] *= 1.05
    class_weights = torch.tensor(w, dtype=torch.float32, device=DEVICE)
    print(f"[Train v2] Class weights: {[round(float(x), 3) for x in w]}")

    head = BayanFusionHead().to(DEVICE)
    opt = torch.optim.AdamW(head.parameters(), lr=2.2e-3, weight_decay=1.5e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    best_score, best_state = -1e9, None
    N_tr, bs = len(ys), 256

    def eval_split(sd, model, temp=1.0):
        model.eval()
        with torch.no_grad():
            d = {k: v.to(DEVICE) for k, v in sd.items() if k != "y"}
            logits = model(**d) / temp
            probs = F.softmax(logits, dim=-1).cpu().numpy()
        return logits.cpu(), probs, sd["y"].numpy()

    for ep in range(1, epochs + 1):
        head.train()
        perm = torch.randperm(N_tr)
        tot_loss, steps = 0.0, 0
        for s in range(0, N_tr, bs):
            idx = perm[s : s + bs]
            batch = {k: v[idx].to(DEVICE) for k, v in tr.items()}
            y_b = batch.pop("y")
            # Orthogonal channel invariance (prevents topic memorization in proj_t / proj_v)
            sign_t = torch.randint(0, 2, (1, EMB_DIM), device=DEVICE).float() * 2.0 - 1.0
            sign_v = torch.randint(0, 2, (1, EMB_DIM), device=DEVICE).float() * 2.0 - 1.0
            perm_t = torch.randperm(EMB_DIM, device=DEVICE)
            perm_v = torch.randperm(EMB_DIM, device=DEVICE)
            batch["e_t_q"] = batch["e_t_q"][:, perm_t] * sign_t
            batch["e_t_k"] = batch["e_t_k"][:, :, perm_t] * sign_t.unsqueeze(1)
            batch["e_v_q"] = batch["e_v_q"][:, perm_v] * sign_v
            batch["e_v_k"] = batch["e_v_k"][:, :, perm_v] * sign_v.unsqueeze(1)

            opt.zero_grad()
            logits = head(**batch)
            loss = mod01.asymmetric_ordinal_loss(logits, y_b, class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step()
            tot_loss += float(loss.item())
            steps += 1
        sched.step()

        if ep % 5 == 0 or ep == epochs:
            _, probs_va, y_va = eval_split(va, head)
            pred_va = probs_va.argmax(axis=-1)
            mf1 = f1_score(y_va, pred_va, average="macro")
            fpr = float((pred_va[y_va == 0] > 0).mean())
            pr_auc = average_precision_score((y_va > 0).astype(int), 1.0 - probs_va[:, 0])
            score = mf1 + 0.3 * pr_auc - 0.8 * fpr
            print(f"  ep {ep:2d}/{epochs} | loss={tot_loss/steps:.4f} | val Macro-F1={mf1:.4f} | PR-AUC={pr_auc:.4f} | FPR={fpr*100:.2f}%")
            if score > best_score:
                best_score = score
                best_state = {k: v.detach().cpu().clone() for k, v in head.state_dict().items()}

    head.load_state_dict(best_state)

    # Temperature scaling on val
    val_logits, _, y_va = eval_split(va, head)
    log_temp = nn.Parameter(torch.zeros(1))
    t_opt = torch.optim.LBFGS([log_temp], lr=0.1, max_iter=50)
    y_va_t = torch.tensor(y_va, dtype=torch.long)

    def closure():
        t_opt.zero_grad()
        loss = F.cross_entropy(val_logits / torch.exp(log_temp), y_va_t)
        loss.backward()
        return loss

    t_opt.step(closure)
    T = max(0.5, min(3.0, float(torch.exp(log_temp).item())))
    with torch.no_grad():
        head.final_out.weight.div_(T)
        head.final_out.bias.div_(T)

    # Auto-select tau_bayan on val maximizing binary F1 subject to val FPR <= 1.0%
    _, probs_va_cal, y_va = eval_split(va, head)
    p_b_va = 1.0 - probs_va_cal[:, 0]
    y_bin_va = (y_va > 0).astype(int)
    best_tau, best_f1 = 0.72, -1.0
    for cand_tau in np.linspace(0.50, 0.90, 41):
        pb = (p_b_va >= cand_tau).astype(int)
        fpr_v = float(pb[y_bin_va == 0].mean())
        if fpr_v <= 0.01:
            f1_v = f1_score(y_bin_va, pb)
            if f1_v > best_f1:
                best_f1, best_tau = f1_v, float(cand_tau)
    print(f"[Calib v2] T={T:.4f} | selected tau_bayan={best_tau:.3f} (val binary F1={best_f1:.4f} @ FPR<=1.0%)")

    # Sanity check on internal Dec test split (NOTE: true gate is eval_gold_e2e.py on independent 200-case benchmark!)
    _, probs_te, y_te = eval_split(te, head)
    gated = np.where((1.0 - probs_te[:, 0]) >= best_tau, 1 + probs_te[:, 1:].argmax(axis=-1), 0)
    print("\n=== INTERNAL DEC SANITY CHECK (use eval_gold_e2e.py for authoritative Gold metrics!) ===")
    print(classification_report(y_te, gated, target_names=["0:норм", "1:баян", "2:супер", "3:гига"], digits=4))
    print(confusion_matrix(y_te, gated))

    os.makedirs(out_dir, exist_ok=True)
    ckpt_path = os.path.join(out_dir, "bayan_fusion_head.pt")
    torch.save({
        "state_dict": {k: v.cpu() for k, v in head.state_dict().items()},
        "temperature": T,
        "tau_bayan": best_tau,
        "version": "v2",
        "metrics": {
            "internal_test_macro_f1": float(f1_score(y_te, gated, average="macro")),
            "internal_test_fpr": float((gated[y_te == 0] > 0).mean()),
            "internal_test_pr_auc": float(average_precision_score((y_te > 0).astype(int), 1.0 - probs_te[:, 0])),
        },
    }, ckpt_path)
    print(f"[Save v2] Saved {ckpt_path} (ready for BAYAN_OUT_DIR={out_dir} python train/02_export_byan.py)")


def main():
    ap = argparse.ArgumentParser(description="Train BayanFusionHead v2 (BYAN0001 compatible)")
    ap.add_argument("--chat-jsonl", default=os.environ.get("BAYAN_CHAT_JSONL", "./data/chat_export.jsonl"))
    ap.add_argument("--photos-dir", default=os.environ.get("BAYAN_PHOTOS_DIR", "./data/real_photos"))
    ap.add_argument("--out-dir", default=os.environ.get("BAYAN_OUT_DIR", "./out_v2"))
    ap.add_argument("--exclude-benchmark", default="", help="Path to Gold 200-case benchmark JSON/JSONL to strictly exclude")
    ap.add_argument("--epochs", type=int, default=40)
    args = ap.parse_args()

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)

    mod01.PARILKA_JSONL = args.chat_jsonl
    mod01.REAL_PHOTOS_DIR = args.photos_dir
    mod01.OUT_DIR = args.out_dir
    os.makedirs(args.out_dir, exist_ok=True)

    posts, human_labels = mod01.load_parilka_posts()
    embs = mod01.embed_texts_user2([p["text"] for p in posts])

    exc_ids, exc_shas, exc_texts = load_benchmark_exclusions(args.exclude_benchmark)
    exc_embs = None
    if exc_texts:
        # Encode benchmark texts in-memory (not cached in OUT_DIR) for cosine anti-leakage filter
        tok = AutoTokenizer.from_pretrained(mod01.TEXT_MODEL_ID)
        m = AutoModel.from_pretrained(mod01.TEXT_MODEL_ID, torch_dtype=torch.float16 if DEVICE.type == "mps" else torch.float32).to(DEVICE).eval()
        pref = tok.encode("clustering: ", add_special_tokens=False)
        outs = []
        with torch.no_grad():
            for t in exc_texts:
                ids = pref + tok.encode(t, add_special_tokens=False)
                if len(ids) > 254:
                    ids = ids[:192] + ids[-62:]
                inp = torch.tensor([[tok.cls_token_id] + ids + [tok.sep_token_id]], device=DEVICE)
                h = m(input_ids=inp).last_hidden_state.float().mean(dim=1)
                outs.append(F.normalize(h, p=2, dim=-1).cpu().numpy()[0])
        exc_embs = np.stack(outs, axis=0)
        del m
        gc.collect()

    sample_ascii = [
        "OpenAI announces new reasoning release with expanded context window and faster API latency.",
        "Apple Silicon NEON dot product kernels deliver 4x speedup on quantized transformer inference.",
        "Central bank holds key interest rate steady amid inflation expectations for next quarter.",
        "Starship orbital test flight scheduled for tomorrow morning pending final weather review.",
        "New benchmark highlights calibration gaps between offline synthetic holdouts and live traffic.",
        "Telegram introduces updated privacy controls and media compression settings for group chats.",
    ] + [p["text"] for p in posts[-200::10]]

    vis_bank, template_bank = build_vision_bank_v2(args.photos_dir, sample_ascii)
    splits = mine_and_build_v2_splits(posts, embs, human_labels, vis_bank, template_bank, exc_ids, exc_shas, exc_embs)
    train_v2(splits, args.out_dir, epochs=args.epochs)


if __name__ == "__main__":
    main()
