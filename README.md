# bayan-checker 🪗

Ultra-fast, zero-framework **C++20** on-device multimodal duplicate/repost ("bayan") detector & Telegram Bot daemon, designed to run natively on mobile ARM64 hardware (e.g., Xiaomi Pad 5 / Snapdragon 860 running postmarketOS) in **< 70 MiB RAM** with **no Python, no PyTorch, no ONNX Runtime, and no autoregressive LLM**.

- **Pretrained weights & Model Card (Hugging Face):** [reflaxess/ParilkaBayan-Nano-56M](https://huggingface.co/reflaxess/ParilkaBayan-Nano-56M)

## Architecture (`ParilkaBayan-Nano-56M`)

Three lightweight neural components packed into a single `mmap`-able `.byan` binary (`76.87 MiB` in `Q8_0`):

1. **Bilingual Text Encoder (RU + EN):** [`deepvk/USER2-small`](https://huggingface.co/deepvk/USER2-small) (ModernBERT-small, `34.4M` params, `d=384`, 12 layers, 6 heads, GeGLU `inter=576`, non-interleaved RoPE `160k`/`10k`, sliding window `±128`, bias-free LayerNorm, mean pooling). Matches Russian paraphrases **and cross-lingual EN ↔ RU news** (`cos = 0.93–0.96`).
2. **Vision Encoder:** [`facebook/dinov2-small`](https://huggingface.co/facebook/dinov2-small) (ViT-S/14 @ `224×224`, `21.6M` params, `d=384`, 12 layers, 6 heads, LayerScale, `[CLS]` pooling). Robust to crops, Telegram recompression, aspect padding, and watermarks.
3. **Multimodal 7-Day Fusion Classifier (`BayanFusionHead`):** `136,261` FP32 params over Top-5 candidates from a rolling 7-day SQLite WAL + RAM ring buffer. Outputs calibrated 4-class softmax probabilities (`T = 0.8853` baked into logits):
   - `0` — Fresh (`норм`, silent)
   - `1` — Bayan (`🪗`)
   - `2` — Super Bayan (`🪗🪗`)
   - `3` — Giga Bayan (`🪗🪗🪗`)
4. **Cross-Modal / Cross-Lingual OCR:** Optional local `tesseract` (`eng+rus`) extracts text from uncaptioned screenshots (e.g., English X/Twitter screenshots) so subsequent Russian Telegram news reposts match via `USER2-small`.

## Real On-Device Benchmarks (`Q8_0`, 4 Threads, Pure CPU)

Hand-tuned ARM64 NEON engine (`N8×K4` pre-packed `4×8` `vdotq_laneq_s32` SDOT GEMM, L1-resident NEON MHA, rational `[5/5]` `verfq`/GELU fused directly into `Q8_0` quantization, exact Layer-11 `[CLS]`-only DINOv2 pruning, lock-free `SYS_futex` thread pool with `BurstGuard`, L1 ring-buffer antialiased image resize, Stage-0 `file_unique_id` + perceptual `dHash/pHash` fast-path):

| Workload (`parilka_bayan_q8_0.byan`, 4 threads) | Xiaomi Pad 5 (`SM8150` Snapdragon 860) | Apple M5 Pro |
|---|---:|---:|
| **Text `USER2-small` (`L=64`)** | **`5.30 ms`** | `1.15 ms` |
| **Text `USER2-small` (`L=128`)** | **`10.59 ms`** | `2.63 ms` |
| **Text `USER2-small` (`L=256`)** | **`26.12 ms`** | `6.30 ms` |
| **Vision `DINOv2-small` (`224×224`)** | **`48.92 ms`** | `11.48 ms` |
| **7-day RingBuffer Scan (`2,000` posts)** | **`0.96 ms`** | `0.07 ms` |
| **Stage-0 Exact Repost (`file_unique_id`)** | **`< 1 ms`** (skips download + DINOv2) | `< 0.1 ms` |

### Numerical Parity & Holdout Metrics

- **Tokenizer parity vs HF `AutoTokenizer`:** `500 / 500` (`100.00%` exact token ID match)
- **C++20 `Q8_0` vs PyTorch FP32:** Text `min_cos = 0.999827`, Vision `min_cos = 0.998845`, FusionHead `max_prob_diff = 3e-7`
- **Temporal Holdout (`1,486` teacher/synthetic-labeled examples):** **Macro-F1 = `0.9802`**, **Accuracy = `98.59%`**, **FPR(fresh) = `0.00%` (`945/945`)**, **ECE = `0.0114`** *(note: offline holdout uses cross-encoder teacher labels + synthetic image augmentations; live production precision/recall on arbitrary user crops is tracked separately)*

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
- [`train/01_mine_and_train.py`](train/01_mine_and_train.py) — hard-negative mining, cross-encoder verification, orthogonal invariance augmentation, temperature calibration
- [`train/02_export_byan.py`](train/02_export_byan.py) — packs `USER2-small` + `DINOv2-small` + `BayanFusionHead` + BPE tokenizer into `BYAN0001` (`Q8_0` & `FP16`)

## License

Apache 2.0 (base encoders `deepvk/USER2-small` and `facebook/dinov2-small` are Apache 2.0; embedded `sqlite3` is Public Domain; `stb_image.h` is MIT/Public Domain).
