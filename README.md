# bayan-checker 🪗

Ultra-fast, zero-framework **C++20** on-device multimodal duplicate/repost ("bayan") detector & Telegram Bot daemon, designed to run natively on mobile ARM64 hardware (e.g., Xiaomi Pad 5 / Snapdragon 860 running postmarketOS) in **< 90 MiB RAM** with **no Python, no PyTorch, no ONNX Runtime, and no autoregressive LLM**.

- **Pretrained weights & Model Card (Hugging Face):** [reflaxess/ParilkaBayan-Nano-56M](https://huggingface.co/reflaxess/ParilkaBayan-Nano-56M)

## Architecture (`ParilkaBayan-Nano-56M v2`)

Three lightweight neural components packed into a single `mmap`-able `.byan` binary (`76.87 MiB` in `Q8_0`):

1. **Bilingual Text Encoder (RU + EN):** [`deepvk/USER2-small`](https://huggingface.co/deepvk/USER2-small) (ModernBERT-small, `34.4M` params, `d=384`, 12 layers, 6 heads, GeGLU `inter=576`, non-interleaved RoPE `160k`/`10k`, sliding window `±128`, bias-free LayerNorm, mean pooling). Matches Russian paraphrases **and cross-lingual EN ↔ RU news**.
2. **Vision Encoder:** [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) (ViT-S/14 @ `224×224`, `21.6M` params, `d=384`, 12 layers, 6 heads, LayerScale, `[CLS]` pooling). Combined with **Stage-0.5 `D4 × ~pHash` guided orientation/inversion recovery** (beats horizontal/vertical flip, 90°/180° rotation, and light↔dark color inversion at ~0.2 ms probe cost).
3. **Multimodal 7-Day Fusion Classifier (`BayanFusionHead v2`):** `136,261` FP32 params over Top-5 candidates from a rolling 7-day SQLite WAL + RAM ring buffer. Outputs calibrated 4-class softmax probabilities (`T = 0.8036` baked into logits):
   - `0` — Fresh (`норм`, silent)
   - `1` — Bayan (`🪗`)
   - `2` — Super Bayan (`🪗🪗`)
   - `3` — Giga Bayan (`🪗🪗🪗`)
4. **Zero-Temp-File Confidence-Gated OCR & 3-Channel Policy (`v2`):**
   - Streams `1152px` grayscale `P5` PGM directly over `stdin` pipe to local `tesseract` (`eng+rus`, TSV word-level LSTM confidence, smart dark-mode auto-invert, no `/tmp` files).
   - Strictly separates **Visual (`vis`)**, **User Caption (`cap`)**, and **Image OCR (`ocr`)** channels (`OcrQualityTier`: `None` / `Usable` / `CleanVetoGrade`; `CaptionKind`: `Empty` / `Stub` / `Editorial`).
   - Defeats **OCR-poisoning** (mirrored/rotated screenshots + sticker overlays), **caption-poisoning** (bait captions), **doodle/scribble occlusion** (via `CleanVetoGrade` OCR rescue), and **same-template different-tweet false positives** (via UI-chrome stripping + asymmetric word/trigram containment veto).
   - **Adversarial Text & Protocol Hardening:** Cyrillic/Greek/Latin homoglyph folding, ZWSP/Bidi/Zalgo stripping, bare scheme-less URL & X-mirror (`fxtwitter`/`vxtwitter`/`fixupx`/`xcancel`) extraction, multi-photo Telegram albums (up to 10 items), `edited_message`, anonymous admin/`sender_chat`, `quote`/`external_reply`, PNG decompression-bomb caps (`4096px / 8 MP`), per-chat rate limiting + HTTP 429 backoff.

## Real On-Device Benchmarks (`Q8_0`, 4 Threads, Pure CPU)

Hand-tuned ARM64 NEON engine (`N8×K4` pre-packed `4×8` `vdotq_laneq_s32` SDOT GEMM, L1-resident NEON MHA, rational `[5/5]` `verfq`/GELU fused directly into `Q8_0` quantization, exact Layer-11 `[CLS]`-only DINOv2 pruning, lock-free `SYS_futex` thread pool with `BurstGuard`, L1 ring-buffer antialiased image resize, Stage-0 `file_unique_id` + perceptual `dHash/pHash` fast-path):

| Workload (`parilka_bayan_q8_0.byan`, 4 threads) | Xiaomi Pad 5 (`SM8150` Snapdragon 860) | Apple M5 Pro |
|---|---:|---:|
| **Text `USER2-small` (`L=64`)** | **`5.30 ms`** | `1.15 ms` |
| **Text `USER2-small` (`L=128`)** | **`10.59 ms`** | `2.63 ms` |
| **Text `USER2-small` (`L=256`)** | **`26.12 ms`** | `6.30 ms` |
| **Vision `DINOv2-small` (`224×224`)** | **`48.92 ms`** | `11.48 ms` |
| **7-day RingBuffer Scan (`2,000` posts)** | **`0.96 ms`** | `0.07 ms` |
| **Stage-0 Exact Repost (`file_unique_id`)** | **`< 1 ms`** (skips download + DINOv2 + OCR) | `< 0.1 ms` |

## Honest Evaluation & Adversarial Red-Team Results (`v1 → v2`)

### 1. Independent 200-Case Gold Benchmark (Leak-Free, Human-Audited E2E on C++20 `Q8_0` Binary)

All 200 evaluation cases (`105` positives across classes `1–3`, `95` hard negatives) were strictly excluded from `v2` training (`msg_id`, text SHA, and semantic near-duplicates `cos >= 0.90` removed prior to mining/splitting) and evaluated end-to-end through the compiled C++20 `bayan-checker` daemon:

| Metric (Independent 200-Case Gold E2E) | `v1` Baseline | **`v2` Hardened** | Delta |
|---|---:|---:|---:|
| **Binary Bayan F1** | `0.6163` | **`0.8515`** | **`+23.5 pts`** |
| **Binary Precision / Recall** | `0.7910` / `0.5048` | **`0.8866` / `0.8190`** | `+9.6` / `+31.4 pts` |
| **False Positive Rate (Hard Negatives)** | `14.74%` (`14/95`) | **`11.58%` (`11/95`)** | `-3.2 pts` |
| **4-Class Macro-F1** | `0.6693` | **`0.7945`** | **`+12.5 pts`** |
| **4-Class Exact / Adjacent Accuracy** | `67.5%` / `85.5%` | **`82.0%` / `94.0%`** | `+14.5` / `+8.5 pts` |
| **Same-Template Different Tweet FPR (`M27–M31`)** | `80.0%` (`4/5` FP) | **`0.0%` (`0/5` FP)** | **`-80.0 pts`** |
| **Visual Hard Negatives & Stub-Caption Traps FPR** | `20.0%` (`2/10` FP) | **`0.0%` (`0/10` FP)** | **`-20.0 pts`** |
| **Cross-Lingual `EN screenshot → RU text` Recall** | `0.0%` (`0/12`) | **`83.3%` (`10/12`)** | **`+83.3 pts`** |
| **Cross-Lingual `RU text → EN screenshot` Recall** | `0.0%` (`0/8`) | **`87.5%` (`7/8`)** | **`+87.5 pts`** |
| **Hard Visual Crops (`25–45%`) Recall** | `20.0%` (`2/10`) | **`70.0%` (`7/10`)** | **`+50.0 pts`** |
| **End-to-End Latency (`p50` / `p95` incl. live OCR)** | — | **`3.07 ms` / `249.16 ms`** | — |

### 2. Live C++20 Adversarial Evasion Suite (`21 / 21 = 100.0%` PASS)

Tested directly against the compiled C++20 `bayan-checker` binary (`parilka_bayan_q8_0.byan` + live `stdin` PGM OCR):
- **Visual & OCR-Poisoning Attacks (`15 / 15` PASS):** `h_flip`, `mirror + "Сука" sticker`, `thick black doodle occlusion`, `heavy cross-scribble`, `triple combo (mirror + doodle + "Сука")`, `rot_90`, `rot_180`, `v_flip`, `invert_colors`, `40% hard crop`, `blur + JPEG q=15`, and 4 bait captions (`"Сука"`, short/medium/120B unrelated captions).
- **Text & URL Evasion Attacks (`6 / 6` PASS):** Cyrillic↔Latin homoglyph spoofing, ZWSP/ZWNJ/Zalgo/Bidi insertion, bare scheme-less X mirrors (`vxtwitter.com`, `xcancel.com`), YouTube `?si=&v=` canonicalization + zero collision on unrelated YouTube videos.

### 3. Numerical Parity (`Q8_0` C++20 vs PyTorch FP32)

- **Tokenizer parity vs HF `AutoTokenizer`:** `500 / 500` (`100.00%` exact token ID match)
- **C++20 `Q8_0` vs PyTorch FP32:** `PASS` (`Peak RSS = 88.92 MiB`)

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
# Run on-device latency benchmark
./build/bayan-checker --mode bench --model ./parilka_bayan_q8_0.byan --threads 4

# Run Telegram Bot daemon (uses dlopen("libcurl.so.4") + embedded SQLite WAL)
export BAYAN_BOT_TOKEN="your_bot_token"
./build/bayan-checker \
  --mode bot \
  --model ./parilka_bayan_q8_0.byan \
  --db ./bayan_cache.db \
  --chat-id -1001234567890 \
  --threads 4
```

Optional HTTP mode (`POST /v1/classify`, `GET /v1/healthz`):

```bash
./build/bayan-checker --mode serve-http --model ./parilka_bayan_q8_0.byan --db ./bayan_cache.db --port 18790
```

## Training & Exporting Your Own `.byan`

Training and export scripts are in [`train/`](train/):
- [`train/01_mine_and_train.py`](train/01_mine_and_train.py) — v1 hard-negative mining & training pipeline
- [`train/03_train_v2_fusion_head.py`](train/03_train_v2_fusion_head.py) — v2 anti-leakage, anisotropy-aware, adversarial-augmented training pipeline
- [`train/02_export_byan.py`](train/02_export_byan.py) — packs `USER2-small` + `DINOv2-small` + `BayanFusionHead` + BPE tokenizer into `BYAN0001` (`Q8_0` & `FP16`)

## License

Apache 2.0 (base encoders `deepvk/USER2-small` and `facebook/dinov2-small` are Apache 2.0; embedded `sqlite3` is Public Domain; `stb_image.h` is MIT/Public Domain).
