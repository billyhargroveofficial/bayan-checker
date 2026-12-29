# bayan-checker 🪗

Ultra-fast, zero-framework **C++20** on-device multimodal **News-Only** duplicate/repost ("bayan") detector & Telegram Bot daemon, designed to run natively on mobile ARM64 hardware (e.g., Xiaomi Pad 5 / Snapdragon 860 running postmarketOS) in **~80 MiB RAM** with **no Python, no PyTorch, no ONNX Runtime, and no autoregressive LLM**.

- **Pretrained weights & Model Card (Hugging Face):** [reflaxess/ParilkaBayan-Nano-56M](https://huggingface.co/reflaxess/ParilkaBayan-Nano-56M)

## Architecture (`ParilkaBayan-Nano-56M v3` — News-Only Bayan Gate)

Four lightweight neural components packed into a single backward-compatible `BYAN0001` `mmap`-able binary (`77.30 MiB` in `Q8_0`):

1. **Bilingual Text Encoder (RU + EN):** [`deepvk/USER2-small`](https://huggingface.co/deepvk/USER2-small) (ModernBERT-small, `34.4M` params, `d=384`, 12 layers, 6 heads, GeGLU `inter=576`, non-interleaved RoPE `160k`/`10k`, sliding window `±128`, bias-free LayerNorm, mean pooling). Matches Russian paraphrases **and cross-lingual EN ↔ RU news**.
2. **Vision Encoder:** [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) (ViT-S/14 @ `224×224`, `21.6M` params, `d=384`, 12 layers, 6 heads, LayerScale, `[CLS]` pooling). Combined with **Stage-0.5 `D4 × ~pHash` guided orientation/inversion recovery** and **Stage-0.6 Sobel deskew** (beats flips, 90°/180° rotations, tilts, and light↔dark color inversion).
3. **Native Multimodal `NewsGateHead` (`v3`):** `111,826` FP32 params (`+0.43 MiB`, **`0.02 ms`** on Snapdragon 860, **zero extra encoder passes**). Runs directly on already-computed `[USER2 text_emb, USER2 ocr_emb, DINOv2 vis_emb]` + `24` single-pass UTF-8 structural/lexical/media-kind features via zero-leak modality projections + L2-norm-preserving masked modality gating + 2-layer `LN+GELU` MLP. Outputs calibrated `p_is_news` (`T = 0.9812` baked, OOF `ECE = 0.0138`, `ROC-AUC = 0.9955`) and a 6-class auxiliary content-type head (`news_text`, `news_screen_bench`, `personal_video`, `math_study`, `ui_leaderboard`, `personal_photo_chat`).
   - Enforces a **Floor-Guarded Asymmetric Log-Linear News Gate** `G_0.65(p_q, p_k)` **above all decision paths** (`exact_media_or_url`, `visual_bayan_protected`, `clean_ocr_rescue`, `cross_modal_en_ru_bayan`, `verbatim_partial_quote`, and `neural_bayan`), with **Verified-News-Match Rescue** for degraded crops of verified news and **Anti-Bait-Caption** dual scoring for casual comments pasted over news screenshots.
   - **Pre-Encoder Media Gate & Smart Cache Hygiene (`tg_bot.cpp` + `cache_store.cpp`):** drops unforwarded personal `Video`/`Animation`/`VideoNote`/`Sticker`/`Audio` and short casual chat at **0 ms** before downloading/encoding, keeps `CaptionKind::UrlOnly` out of `USER2`, strips `@*_bot` pings, rejects flat/black video frames, fixes `youtube.com/playlist?list=` canonicalization, and stops polluting the 7-day SQLite ring buffer with non-news items.
4. **Multimodal 7-Day Fusion Classifier (`BayanFusionHead`):** `136,261` FP32 params over Top-5 candidates from a rolling 7-day SQLite WAL + RAM ring buffer. Outputs calibrated 4-class severity (`0` Fresh / `1` `🪗` / `2` `🪗🪗` / `3` `🪗🪗🪗`).

## Real On-Device Benchmarks (`Q8_0`, 4 Threads, Pure CPU)

Hand-tuned ARM64 NEON engine (`N8×K4` pre-packed `4×8` `vdotq_laneq_s32` SDOT GEMM, L1-resident NEON MHA, rational `[5/5]` `verfq`/GELU fused into `Q8_0` quantization, exact Layer-11 `[CLS]`-only DINOv2 pruning, lock-free `SYS_futex` thread pool with `BurstGuard`, L1 ring-buffer antialiased image resize):

| Workload (`parilka_bayan_q8_0.byan` v3, 4 threads) | Xiaomi Pad 5 (`SM8150` Snapdragon 860) | Apple M5 Pro |
|---|---:|---:|
| **Text `USER2-small` (`L=64`)** | **`5.18 ms`** | `1.29 ms` |
| **Text `USER2-small` (`L=128`)** | **`10.62 ms`** | `2.63 ms` |
| **Text `USER2-small` (`L=256`)** | **`26.26 ms`** | `7.04 ms` |
| **Vision `DINOv2-small` (`224×224`)** | **`48.93 ms`** | `12.07 ms` |
| **7-day RingBuffer Scan (`2,000` posts)** | **`1.11 ms`** | `0.08 ms` |
| **`NewsGateHead v3` (FP32, 3-mod)** | **`0.02 ms`** | `0.01 ms` |
| **Peak RSS (`--mode bench`)** | **`79.93 MiB`** | `113.00 MiB` |
| **Unforwarded personal video / short chat** | **`0 ms`** (pre-encoder drop) | `0 ms` |

## Honest Evaluation Results (`v1 → v2 → v3`, Leak-Free C++20 `Q8_0` E2E)

All evaluation benchmarks (`Gold-200`, `Gold-v3-NonNews-100`, and the `#402971` adversarial suite) were strictly excluded from training (`msg_id`, text SHA-256, URLs, source DB pairs, and semantic near-duplicates `cos >= 0.93` removed prior to training) and evaluated end-to-end through the compiled C++20 binary:

| Benchmark & Metric (C++20 `Q8_0` E2E) | `v1` | `v2` | **`v3` (News-Only)** | `v2 → v3` Delta |
|---|---:|---:|---:|---:|
| **`Gold-v3-NonNews-100` FPR** (videos, math quizzes, UI/leagues, personal photos, bot pings, shopping/hobby URLs) | — | `95.00%` (`95/100`) | **`1.00%` (`1/100`)** | **`-94.00 pts`** |
| **9 Non-News duplicates inside `Gold-200`** (`H56, H58..H60, M01, M02, M11, M17, M18`) | — | `100.0%` (`9/9` FP) | **`0.0%` (`0/9` FP)** | **`-100.0 pts`** |
| **`Gold-v3-News` (96 true news pos / 104 neg) Precision / Recall / F1** | — | `0.798 / 0.823 / 0.810` | **`0.880 / 0.844 / 0.862`** | **`+5.2 pts F1`** |
| **Combined `Gold-v3` (300 cases: 96 news pos / 204 neg) F1 / FPR** | — | `0.54 / 56.4%` (`115/204`) | **`0.857 / 5.88%` (`12/204`)** | **`+31.7 pts F1, -50.5 pts FPR`** |
| **Cross-Lingual EN ↔ RU News Recall (`M36–M55`)** | `0.0%` | `85.0%` (`17/20`) | **`95.0%` (`19/20`: EN→RU `91.7%`, RU→EN `100.0%`)** | **`+10.0 pts`** |
| **Same-Template Different Tweet FPR (`M27–M31`)** | `80.0%` | `0.0%` (`0/5`) | **`0.0%` (`0/5`)** | Maintained |
| **`#402971` Adversarial News Attacks** (mirror+sticker, doodle, triple combo, rot90/180, invert, crop, bait captions, homoglyphs, X mirrors) | — | `20/20` | **`19/20`** *(bare non-news YT URL intentionally rejected)* | Robust |
| **Numerical Parity (Tokenizer / Text / FusionHead / `NewsGateHead`)** | PASS | PASS | **500/500 / `0.9999` / `1e-7` / `2e-7`** | Exact FP32 parity |

## Quick Start

### 1. Download Weights

```bash
hf download reflaxess/ParilkaBayan-Nano-56M parilka_bayan_q8_0.byan --local-dir .
```

### 2. Build (macOS / Linux ARM64 / x86_64)

```bash
cmake -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j
```

For Snapdragon 860 (`Cortex-A76`, `ARMv8.2-A + fp16 + dotprod + rcpc`):

```bash
cmake -B build-nabu -DTARGET_NABU=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-nabu -j
```

### 3. Benchmark & Run Telegram Bot

```bash
# On-device latency benchmark
./build/bayan-checker --mode bench --model ./parilka_bayan_q8_0.byan --threads 4

# Telegram Bot daemon (dlopen libcurl + embedded SQLite WAL)
export BAYAN_BOT_TOKEN="your_bot_token"
./build/bayan-checker \
  --mode bot \
  --model ./parilka_bayan_q8_0.byan \
  --db ./bayan_cache.db \
  --chat-ids -1001234567890 \
  --threads 4
```

Optional HTTP mode (`POST /v1/classify`, `GET /v1/healthz`):

```bash
./build/bayan-checker --mode serve-http --model ./parilka_bayan_q8_0.byan --db ./bayan_cache.db --port 18790
```

## Training & Exporting Your Own `.byan`

Training and export scripts live in [`train/`](train/):
- [`train/01_mine_and_train.py`](train/01_mine_and_train.py) — v1 hard-negative mining & training pipeline
- [`train/03_train_v2_fusion_head.py`](train/03_train_v2_fusion_head.py) — v2 anti-leakage, anisotropy-aware, adversarial-augmented training pipeline
- [`train/04_train_v3_news_gate.py`](train/04_train_v3_news_gate.py) — v3 multi-task `NewsGateHead` training & calibration (`News vs Non-News` + 6-class aux head)
- [`train/02_export_byan.py`](train/02_export_byan.py) — packs `USER2-small` + `DINOv2-small` + `BayanFusionHead` + `NewsGateHead` + BPE tokenizer into `BYAN0001` (`Q8_0` & `FP16`)

## License

Apache 2.0 (base encoders `deepvk/USER2-small` and `facebook/dinov2-small` are Apache 2.0; embedded `sqlite3` is Public Domain; `stb_image.h` is MIT/Public Domain).
