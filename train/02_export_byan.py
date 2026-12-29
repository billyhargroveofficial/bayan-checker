#!/usr/bin/env python3
"""
Export ParilkaBayan-Nano-56M (deepvk/USER2-small + facebook/dinov2-small + BayanFusionHead + BPE Tokenizer)
into a single 64-byte aligned zero-copy mmap binary (.byan) with Q8_0 (block-32 int8 + fp16 scale)
linear layers, FP16 token embeddings, and FP32 norms/biases/head.

Also generates:
  1. golden_parity.bin  — PyTorch FP32 reference embeddings + 4-class logits/probs on real texts & photos
  2. tokenizer_500.json — 500 real Parilka messages + exact HF AutoTokenizer token IDs (Gate 1)
"""
import os
import json
import glob
import math
import struct
import hashlib
import random
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoTokenizer

from importlib.machinery import SourceFileLoader
mod01 = SourceFileLoader(
    "train01",
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "01_mine_and_train.py"),
).load_module()

OUT_DIR = os.environ.get("BAYAN_OUT_DIR", "./out")
PARILKA_JSONL = os.environ.get("BAYAN_CHAT_JSONL", "./data/chat_export.jsonl")
REAL_PHOTOS_DIR = os.environ.get("BAYAN_PHOTOS_DIR", "./data/real_photos")

MAGIC = b"BYAN0001"
ALIGN = 64

# Tensor dtype codes (matches src/engine/byan_format.hpp)
DTYPE_FP32 = 0
DTYPE_FP16 = 1
DTYPE_Q8_0 = 2  # Per-32-element block: fp16 scale (2B) + 32x int8 (32B) = 34B per block (padded rows multiple of 32)


def align_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) & ~(a - 1)


def quantize_q8_0(w: np.ndarray) -> bytes:
    """
    Quantize 2D matrix [rows, cols] (cols % 32 == 0) into row-major Q8_0 blocks:
    For each block of 32 floats: scale = max(|x|) / 127.0 (stored as fp16), q = round(x / scale) int8.
    Stored as contiguous scales[rows, cols//32] (fp16) followed by quants[rows, cols] (int8)
    for 100% aligned NEON vld1q_s8 loads!
    """
    w = np.ascontiguousarray(w, dtype=np.float32)
    assert w.ndim == 2 and w.shape[1] % 32 == 0, f"Bad shape for Q8_0: {w.shape}"
    rows, cols = w.shape
    nb = cols // 32
    blocks = w.reshape(rows, nb, 32)
    amax = np.max(np.abs(blocks), axis=-1)  # [rows, nb]
    scales_f32 = amax / 127.0
    scales_f16 = scales_f32.astype(np.float16)
    # Use exact decoded fp16 scale during quantization for minimal error!
    inv_scale = np.where(scales_f16.astype(np.float32) > 0, 1.0 / scales_f16.astype(np.float32), 0.0)
    q = np.clip(np.round(blocks * inv_scale[..., None]), -127, 127).astype(np.int8)
    # Pack: scales_f16 (aligned to 64B) + q (int8 [rows, cols])
    s_bytes = scales_f16.tobytes()
    pad = align_up(len(s_bytes)) - len(s_bytes)
    return s_bytes + (b"\x00" * pad) + q.tobytes()


def build_tokenizer_blob(tok) -> bytes:
    """
    Serialize HuggingFace ByteLevel BPE tokenizer into compact binary blob for C++:
      uint32 vocab_size
      uint32 num_merges
      uint32 num_added
      uint32 cls_id, sep_id, pad_id, unk_id
      vocab entries: [uint16 len, bytes utf8_token] * vocab_size (ordered by id 0..vocab_size-1)
      merges: [uint32 id_a, uint32 id_b, uint32 id_merged] * num_merges (in rank order!)
      added_tokens: [uint32 id, uint8 special, uint16 len, bytes content] * num_added
    """
    tj = json.loads(tok.backend_tokenizer.to_str())
    vocab_map = tj["model"]["vocab"]  # token_str -> id
    max_id = max(vocab_map.values())
    added = tj.get("added_tokens", [])
    for a in added:
        max_id = max(max_id, int(a["id"]))
    vocab_size = max_id + 1

    id_to_tok = [""] * vocab_size
    for s, tid in vocab_map.items():
        id_to_tok[int(tid)] = s
    for a in added:
        id_to_tok[int(a["id"])] = a["content"]

    merges_raw = tj["model"].get("merges", [])
    merges = []
    for m in merges_raw:
        if isinstance(m, str):
            a_s, b_s = m.split(" ", 1)
        else:
            a_s, b_s = m[0], m[1]
        id_a = vocab_map[a_s]
        id_b = vocab_map[b_s]
        id_m = vocab_map[a_s + b_s]
        merges.append((id_a, id_b, id_m))

    buf = bytearray()
    buf += struct.pack(
        "<7I",
        vocab_size,
        len(merges),
        len(added),
        int(tok.cls_token_id),
        int(tok.sep_token_id),
        int(tok.pad_token_id),
        int(tok.unk_token_id),
    )
    for s in id_to_tok:
        b = s.encode("utf-8")
        buf += struct.pack("<H", len(b)) + b
    for a, b, m_id in merges:
        buf += struct.pack("<3I", a, b, m_id)
    for a in added:
        b = a["content"].encode("utf-8")
        buf += struct.pack("<IBH", int(a["id"]), 1 if a.get("special", False) else 0, len(b)) + b
    return bytes(buf)


def export_model(quant_mode: str = "q8_0"):
    print(f"[Export] Loading models (quant={quant_mode})...")
    tok = AutoTokenizer.from_pretrained(mod01.TEXT_MODEL_ID)
    m_t = AutoModel.from_pretrained(mod01.TEXT_MODEL_ID, torch_dtype=torch.float32).eval()
    m_v = AutoModel.from_pretrained(mod01.VIS_MODEL_ID, torch_dtype=torch.float32).eval()

    ckpt = torch.load(os.path.join(OUT_DIR, "bayan_fusion_head.pt"), map_location="cpu", weights_only=False)
    head = mod01.BayanFusionHead().eval()
    head.load_state_dict(ckpt["state_dict"])
    tau_bayan = float(ckpt["tau_bayan"])

    # Optional v3 NewsGateHead (backward-compatible extension inside BYAN0001!)
    news_ckpt_path = os.path.join(OUT_DIR, "news_gate_head.pt")
    news_ckpt = None
    tau_news = 0.0
    tau_news_floor = 0.0
    feature_flags = 0
    news_head_ver = 0
    news_meta_dim = 0
    news_aux_classes = 0
    if os.path.exists(news_ckpt_path):
        news_ckpt = torch.load(news_ckpt_path, map_location="cpu", weights_only=False)
        tau_news = float(news_ckpt.get("tau_news", 0.50))
        tau_news_floor = float(news_ckpt.get("tau_news_floor", 0.15))
        feature_flags = (1 << 0) | (1 << 3)  # BYAN_FLAG_NEWS_GATE_V1 | BYAN_FLAG_NEWS_TEMP_BAKED
        news_head_ver = 1
        news_meta_dim = 24
        news_aux_classes = 6
        print(f"[Export] Including v3 NewsGateHead (tau_news={tau_news:.4f}, floor={tau_news_floor:.2f})")

    tensors = []  # list of (name, dtype, shape, raw_bytes)

    def add_tensor(name: str, arr: np.ndarray, force_dtype: int | None = None):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if force_dtype is None:
            if quant_mode == "q8_0" and arr.ndim == 2 and arr.shape[1] % 32 == 0 and arr.size >= 4096:
                dt = DTYPE_Q8_0
            elif arr.ndim == 2 and arr.size >= 4096:
                dt = DTYPE_FP16
            else:
                dt = DTYPE_FP32
        else:
            dt = force_dtype

        if dt == DTYPE_Q8_0:
            raw = quantize_q8_0(arr)
        elif dt == DTYPE_FP16:
            raw = arr.astype(np.float16).tobytes()
        else:
            raw = arr.astype(np.float32).tobytes()
        tensors.append((name, dt, list(arr.shape), raw))

    # --- 1. Text Encoder (deepvk/USER2-small) ---
    sd_t = {k: v.detach().cpu().numpy() for k, v in m_t.state_dict().items()}
    # Keep token embeddings in FP16 for super-fast row lookup & high accuracy
    add_tensor("t.tok_emb", sd_t["embeddings.tok_embeddings.weight"], force_dtype=DTYPE_FP16)
    add_tensor("t.emb_norm", sd_t["embeddings.norm.weight"], force_dtype=DTYPE_FP32)
    for l in range(12):
        if l > 0:
            add_tensor(f"t.l{l}.attn_norm", sd_t[f"layers.{l}.attn_norm.weight"], force_dtype=DTYPE_FP32)
        add_tensor(f"t.l{l}.wqkv", sd_t[f"layers.{l}.attn.Wqkv.weight"])
        add_tensor(f"t.l{l}.wo", sd_t[f"layers.{l}.attn.Wo.weight"])
        add_tensor(f"t.l{l}.mlp_norm", sd_t[f"layers.{l}.mlp_norm.weight"], force_dtype=DTYPE_FP32)
        add_tensor(f"t.l{l}.wi", sd_t[f"layers.{l}.mlp.Wi.weight"])
        add_tensor(f"t.l{l}.mlp_wo", sd_t[f"layers.{l}.mlp.Wo.weight"])
    add_tensor("t.final_norm", sd_t["final_norm.weight"], force_dtype=DTYPE_FP32)

    # --- 2. Vision Encoder (facebook/dinov2-small @ 224x224) ---
    sd_v = {k: v.detach().cpu().numpy() for k, v in m_v.state_dict().items()}
    # Pre-interpolate position embeddings to 257x384 in exact PyTorch FP32!
    with torch.no_grad():
        dummy_pix = torch.zeros(1, 3, 224, 224, dtype=torch.float32)
        patch_out = m_v.embeddings.patch_embeddings(dummy_pix)
        cls_tok = m_v.embeddings.cls_token.expand(1, -1, -1)
        emb_cat = torch.cat((cls_tok, patch_out), dim=1)
        pos_224 = m_v.embeddings.interpolate_pos_encoding(emb_cat, 224, 224)[0].cpu().numpy()  # [257, 384]
    assert pos_224.shape == (257, 384), pos_224.shape

    add_tensor("v.cls_token", sd_v["embeddings.cls_token"][0, 0], force_dtype=DTYPE_FP32)  # [384]
    add_tensor("v.pos_emb", pos_224, force_dtype=DTYPE_FP32)  # [257, 384]
    # Patch projection [384, 3, 14, 14] -> [384, 588] (FP16 because 588 % 32 != 0!)
    add_tensor("v.patch_w", sd_v["embeddings.patch_embeddings.projection.weight"].reshape(384, 588), force_dtype=DTYPE_FP16)
    add_tensor("v.patch_b", sd_v["embeddings.patch_embeddings.projection.bias"], force_dtype=DTYPE_FP32)

    for l in range(12):
        add_tensor(f"v.l{l}.norm1_w", sd_v[f"encoder.layer.{l}.norm1.weight"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.norm1_b", sd_v[f"encoder.layer.{l}.norm1.bias"], force_dtype=DTYPE_FP32)
        # Fuse q,k,v into [1152, 384] and bias [1152]
        wqkv = np.concatenate([
            sd_v[f"encoder.layer.{l}.attention.q_proj.weight"],
            sd_v[f"encoder.layer.{l}.attention.k_proj.weight"],
            sd_v[f"encoder.layer.{l}.attention.v_proj.weight"],
        ], axis=0)
        bqkv = np.concatenate([
            sd_v[f"encoder.layer.{l}.attention.q_proj.bias"],
            sd_v[f"encoder.layer.{l}.attention.k_proj.bias"],
            sd_v[f"encoder.layer.{l}.attention.v_proj.bias"],
        ], axis=0)
        add_tensor(f"v.l{l}.wqkv", wqkv)
        add_tensor(f"v.l{l}.bqkv", bqkv, force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.wo", sd_v[f"encoder.layer.{l}.attention.o_proj.weight"])
        add_tensor(f"v.l{l}.bo", sd_v[f"encoder.layer.{l}.attention.o_proj.bias"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.ls1", sd_v[f"encoder.layer.{l}.layer_scale1.lambda1"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.norm2_w", sd_v[f"encoder.layer.{l}.norm2.weight"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.norm2_b", sd_v[f"encoder.layer.{l}.norm2.bias"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.fc1_w", sd_v[f"encoder.layer.{l}.mlp.fc1.weight"])
        add_tensor(f"v.l{l}.fc1_b", sd_v[f"encoder.layer.{l}.mlp.fc1.bias"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.fc2_w", sd_v[f"encoder.layer.{l}.mlp.fc2.weight"])
        add_tensor(f"v.l{l}.fc2_b", sd_v[f"encoder.layer.{l}.mlp.fc2.bias"], force_dtype=DTYPE_FP32)
        add_tensor(f"v.l{l}.ls2", sd_v[f"encoder.layer.{l}.layer_scale2.lambda1"], force_dtype=DTYPE_FP32)

    add_tensor("v.final_norm_w", sd_v["layernorm.weight"], force_dtype=DTYPE_FP32)
    add_tensor("v.final_norm_b", sd_v["layernorm.bias"], force_dtype=DTYPE_FP32)

    # --- 3. BayanFusionHead (all FP32, < 0.6 MiB) ---
    for k, v in head.state_dict().items():
        add_tensor(f"h.{k}", v.detach().cpu().numpy(), force_dtype=DTYPE_FP32)

    # --- 3b. Optional v3 NewsGateHead (26 FP32 tensors, 438.6 KiB) ---
    if news_ckpt is not None:
        for k, v in news_ckpt["state_dict"].items():
            add_tensor(f"n.{k}", v.detach().cpu().numpy(), force_dtype=DTYPE_FP32)

    # --- 4. Tokenizer blob ---
    tok_blob = build_tokenizer_blob(tok)

    # --- 5. Assemble 64-byte aligned .byan file ---
    # Header (128 bytes):
    #   char magic[8] = "BYAN0001"
    #   uint32 version = 1
    #   uint32 num_tensors
    #   uint64 tok_offset
    #   uint64 tok_size
    #   uint64 dir_offset
    #   uint64 data_offset
    #   float tau_bayan
    #   uint32 text_vocab_size, text_d, text_layers, text_heads, text_inter, text_local_win
    #   float text_global_theta, text_local_theta, text_norm_eps
    #   uint32 vis_d, vis_layers, vis_heads, vis_ff, vis_patches
    #   float vis_norm_eps
    #   reserved padding to 128 bytes
    header_size = 128
    # Directory entry (64 bytes each):
    #   char name[32] (null-padded)
    #   uint32 dtype, ndim, d0, d1
    #   uint64 offset (relative to file start), nbytes
    dir_offset = header_size
    dir_size = len(tensors) * 64
    tok_offset = align_up(dir_offset + dir_size)
    data_offset = align_up(tok_offset + len(tok_blob))

    cur_off = data_offset
    dir_bytes = bytearray()
    data_chunks = []
    for name, dt, shape, raw in tensors:
        nb = name.encode("ascii")
        assert len(nb) < 32, f"Tensor name too long: {name}"
        d0 = shape[0] if len(shape) >= 1 else 1
        d1 = shape[1] if len(shape) >= 2 else 1
        dir_bytes += struct.pack("<32sIIIIQQ", nb.ljust(32, b"\x00"), dt, len(shape), d0, d1, cur_off, len(raw))
        data_chunks.append((cur_off, raw))
        cur_off = align_up(cur_off + len(raw))

    hdr = struct.pack(
        "<8sIIQQQQf6I3f5IfffIBBBB",
        MAGIC,
        1,
        len(tensors),
        tok_offset,
        len(tok_blob),
        dir_offset,
        data_offset,
        tau_bayan,
        50368, 384, 12, 6, 576, 256,
        160000.0, 10000.0, 1e-5,
        384, 12, 6, 1536, 256,
        1e-6,
        tau_news,
        tau_news_floor,
        feature_flags,
        news_head_ver,
        news_meta_dim,
        news_aux_classes,
        0,
    )
    assert len(hdr) == header_size, f"Expected 128B header, got {len(hdr)}"

    out_path = os.path.join(OUT_DIR, f"parilka_bayan_{quant_mode}.byan")
    with open(out_path, "wb") as f:
        f.write(hdr)
        f.write(dir_bytes)
        f.write(b"\x00" * (tok_offset - f.tell()))
        f.write(tok_blob)
        f.write(b"\x00" * (data_offset - f.tell()))
        for off, raw in data_chunks:
            if f.tell() < off:
                f.write(b"\x00" * (off - f.tell()))
            f.write(raw)

    sz_mb = os.path.getsize(out_path) / (1024 * 1024)
    print(f"[Export] Wrote {out_path} ({sz_mb:.2f} MiB, {len(tensors)} tensors, tok={len(tok_blob)/1024:.1f} KiB)")
    return out_path, tok, m_t, m_v, head


@torch.no_grad()
def generate_golden_and_tokenizer_tests(tok, m_t, m_v, head):
    # 1. 500 real Parilka messages for Gate 1 (100% ByteLevel BPE parity)
    samples = []
    with open(PARILKA_JSONL, "r", encoding="utf-8") as f:
        lines = f.readlines()
    rng = random.Random(1234)
    rng.shuffle(lines)
    for line in lines:
        m = json.loads(line)
        txt = (m.get("text") or "").strip()
        if not txt or len(txt) > 600:
            continue
        ids = tok.encode("clustering: " + txt, add_special_tokens=True)
        if len(ids) > 256:
            ids = ids[:193] + ids[-63:]
        samples.append({"text": "clustering: " + txt, "ids": ids})
        if len(samples) >= 500:
            break
    tok_test_path = os.path.join(OUT_DIR, "tokenizer_500.json")
    with open(tok_test_path, "w", encoding="utf-8") as f:
        json.dump(samples, f, ensure_ascii=False)
    print(f"[Golden] Wrote {len(samples)} tokenizer parity tests -> {tok_test_path}")

    # 2. Golden numerical parity (10 texts + 5 real photos + 10 fusion head tests)
    test_texts = [
        "clustering: Шаурма за 500 рублей может стать нормой уже к весне, предупреждают предприниматели",
        "clustering: Telegram начал скрывать получателей платных реакций у пользователей с российскими номерами.",
        "clustering: Мы вступили в программную сингулярность, пишет глава Claude Code Борис Черный в новом эссе.",
        "clustering: Баян чекер на C++ для Xiaomi Pad 5 с NEON SDOT и Vulkan Compute",
        "clustering: Жить в России станет ещё хуже — глава ВЦИОМ дал прогноз на 2027 год.",
        "clustering: OpenAI released GPT-6.3 Astra with 2M context window and native multimodal vision!",
        "clustering: ‼️СРОЧНО: ЦБ оставил ключевую ставку на прежнем уровне 21%",
        "clustering: https://youtu.be/dQw4w9WgXcQ ебать какой гигабаян",
        "clustering: короткий тест",
        "clustering: " + "повтор новости о том как нейросети переписывают бекенд на си плюс плюс " * 8,
    ]
    text_goldens = []
    for txt in test_texts:
        ids = tok.encode(txt, add_special_tokens=True)
        inp = torch.tensor([ids], dtype=torch.long)
        out = m_t(input_ids=inp).last_hidden_state[0]  # [L, 384]
        emb = F.normalize(out.mean(dim=0), p=2, dim=-1).numpy().astype(np.float32)
        text_goldens.append({"text": txt, "ids": ids, "emb": emb.tolist()})

    photo_paths = sorted(glob.glob(os.path.join(REAL_PHOTOS_DIR, "*.jpg")))[:5]
    vis_goldens = []
    for p in photo_paths:
        im = Image.open(p).convert("RGB")
        pix = mod01.image_to_tensor_224(im)  # [3, 224, 224]
        dh = mod01.compute_dhash64(im)
        out = m_v(pixel_values=pix.unsqueeze(0)).last_hidden_state[0, 0]  # [384]
        emb = F.normalize(out, p=2, dim=-1).numpy().astype(np.float32)
        vis_goldens.append({"path": p, "dhash": int(dh), "emb": emb.tolist()})

    # Head golden tests (deterministic random + real embeddings)
    rng_np = np.random.default_rng(777)
    head_goldens = []
    for hi in range(6):
        e_t_q = np.array(text_goldens[hi]["emb"], dtype=np.float32)
        e_v_q = np.array(vis_goldens[hi % len(vis_goldens)]["emb"], dtype=np.float32) if vis_goldens else np.zeros(384, np.float32)
        has_t_q = 1.0
        has_v_q = 1.0 if (hi % 2 == 0 and vis_goldens) else 0.0
        e_t_k = np.zeros((5, 384), np.float32)
        e_v_k = np.zeros((5, 384), np.float32)
        has_t_k = np.zeros((5, 1), np.float32)
        has_v_k = np.zeros((5, 1), np.float32)
        pf = np.zeros((5, 24), np.float32)
        vm = np.zeros((5,), np.float32)
        n_c = (hi % 4) + 1
        for ci in range(n_c):
            vm[ci] = 1.0
            e_t_k[ci] = np.array(text_goldens[(hi + ci) % len(text_goldens)]["emb"], dtype=np.float32)
            has_t_k[ci, 0] = 1.0
            if has_v_q > 0.5:
                e_v_k[ci] = np.array(vis_goldens[(hi + ci) % len(vis_goldens)]["emb"], dtype=np.float32)
                has_v_k[ci, 0] = 1.0
            pf[ci] = rng_np.uniform(0.0, 1.0, size=24).astype(np.float32)
        gf = rng_np.uniform(0.0, 1.0, size=16).astype(np.float32)

        logits = head(
            torch.tensor([e_t_q]),
            torch.tensor([e_v_q]),
            torch.tensor([[has_t_q]], dtype=torch.float32),
            torch.tensor([[has_v_q]], dtype=torch.float32),
            torch.tensor([e_t_k]),
            torch.tensor([e_v_k]),
            torch.tensor([has_t_k]),
            torch.tensor([has_v_k]),
            torch.tensor([pf]),
            torch.tensor([vm]),
            torch.tensor([gf]),
        )[0]
        probs = F.softmax(logits, dim=-1)
        head_goldens.append({
            "e_t_q": e_t_q.tolist(), "e_v_q": e_v_q.tolist(),
            "has_t_q": has_t_q, "has_v_q": has_v_q,
            "e_t_k": e_t_k.tolist(), "e_v_k": e_v_k.tolist(),
            "has_t_k": has_t_k.squeeze(-1).tolist(), "has_v_k": has_v_k.squeeze(-1).tolist(),
            "pair_feats": pf.tolist(), "valid_mask": vm.tolist(), "global_feats": gf.tolist(),
            "logits": logits.numpy().tolist(), "probs": probs.numpy().tolist(),
        })

    golden_obj = {"texts": text_goldens, "vision": vis_goldens, "head": head_goldens}
    news_ckpt_path = os.path.join(OUT_DIR, "news_gate_head.pt")
    if os.path.exists(news_ckpt_path):
        nckpt = torch.load(news_ckpt_path, map_location="cpu", weights_only=False)
        if "parity_cases" in nckpt:
            golden_obj["news_gate"] = nckpt["parity_cases"]
    golden_path = os.path.join(OUT_DIR, "golden_parity.json")
    with open(golden_path, "w", encoding="utf-8") as f:
        json.dump(golden_obj, f)
    print(f"[Golden] Wrote PyTorch reference parity bundle -> {golden_path}")


if __name__ == "__main__":
    p_q8, tok, m_t, m_v, head = export_model("q8_0")
    export_model("fp16")
    generate_golden_and_tokenizer_tests(tok, m_t, m_v, head)
