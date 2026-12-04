# -*- coding: utf-8 -*-
"""bge-m3 编码器：一次前向同时产出 稠密(CLS,1024,L2归一) + 稀疏(词权重)。

不依赖 FlagEmbedding / sentence-transformers，只用 transformers 手动实现：
  稠密 = last_hidden_state[:,0] 再 L2 归一（与 1_Pooling/config.json 的 cls 池化一致）
  稀疏 = relu(H @ W_lex^T + b)，再对同一 token 取 max（BGE-M3 官方 lexical weight 做法）
"""
import json
import threading
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModel

import config

_lock = threading.Lock()
_state = {"tok": None, "model": None, "lex_w": None, "lex_b": None, "device": "cpu"}


def _device():
    if config.EMBED_DEVICE == "cuda" and torch.cuda.is_available():
        return "cuda"
    return "cpu"


def load():
    """线程安全懒加载。"""
    with _lock:
        if _state["model"] is not None:
            return _state
        dev = _device()
        tok = AutoTokenizer.from_pretrained(config.EMBED_MODEL_PATH)
        model = AutoModel.from_pretrained(config.EMBED_MODEL_PATH, dtype=torch.float16)
        model = model.to(dev).eval()

        import os
        sp_path = os.path.join(config.EMBED_MODEL_PATH, "sparse_linear.pt")
        w = b = None
        if os.path.exists(sp_path):
            sd = torch.load(sp_path, map_location="cpu", weights_only=False)
            w = sd["weight"].to(dev).to(torch.float16)
            b = sd["bias"].to(dev).to(torch.float16) if "bias" in sd else None

        _state.update(tok=tok, model=model, lex_w=w, lex_b=b, device=dev)
        return _state


def count_tokens(text: str) -> int:
    st = load()
    return len(st["tok"].encode(text, add_special_tokens=False))


def _sparse_from_hidden(H, enc, tok, lex_w, lex_b, topk=256):
    """(B,L,1024) -> list[dict[token_id_str, weight]]"""
    with torch.no_grad():
        logits = H @ lex_w.T
        if lex_b is not None:
            logits = logits + lex_b
        lex = torch.relu(logits).squeeze(-1)          # (B,L)
    ids = enc["input_ids"]
    mask = enc["attention_mask"].bool()
    lex = lex.masked_fill(~mask, 0.0)
    specials = set(tok.all_special_ids)

    out = []
    lex_cpu = lex.float().cpu().numpy()
    ids_cpu = ids.cpu().numpy()
    for i in range(lex_cpu.shape[0]):
        row = lex_cpu[i]
        nz = np.nonzero(row)[0]
        d = {}
        for p in nz:
            tid = int(ids_cpu[i][p])
            if tid in specials:
                continue
            v = float(row[p])
            if v > d.get(str(tid), 0.0):
                d[str(tid)] = v
        if len(d) > topk:
            top = sorted(d.items(), key=lambda kv: -kv[1])[:topk]
            d = dict(top)
        out.append(d)
    return out


def encode(texts, batch_size=8, max_length=512, want_sparse=True):
    """返回 (dense: np.float32[n,1024] 已归一, sparse: list[dict] 或 None)"""
    if not texts:
        return np.zeros((0, config.EMBED_DIM), dtype=np.float32), []
    st = load()
    tok, model, dev = st["tok"], st["model"], st["device"]

    all_dense, all_sparse = [], []
    for i in range(0, len(texts), batch_size):
        batch = [t if t.strip() else " " for t in texts[i:i + batch_size]]
        enc = tok(batch, padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt").to(dev)
        with torch.no_grad():
            H = model(**enc).last_hidden_state
            dense = torch.nn.functional.normalize(H[:, 0].float(), p=2, dim=1)
        all_dense.append(dense.cpu().numpy().astype(np.float32))
        if want_sparse:
            all_sparse.extend(_sparse_from_hidden(
                H, enc, tok, st["lex_w"], st["lex_b"]))
    dense_np = np.vstack(all_dense)
    return dense_np, (all_sparse if want_sparse else [])


def encode_query(text):
    """查询侧：bge-m3 无需指令前缀，直接编码。"""
    d, s = encode([text], batch_size=1, max_length=256)
    return d[0], (s[0] if s else {})


# ---------- 向量序列化 ----------
def dense_to_blob(v: np.ndarray) -> bytes:
    return np.asarray(v, dtype=np.float32).tobytes()


def blob_to_dense(b: bytes, dim=config.EMBED_DIM) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float32, count=dim).astype(np.float32)


def sparse_to_json(d: dict) -> str:
    return json.dumps(d, separators=(",", ":"))


def sparse_from_json(s: str) -> dict:
    return json.loads(s) if s else {}


def gpu_mem_gb():
    if torch.cuda.is_available():
        return round(torch.cuda.memory_allocated() / 2 ** 30, 2)
    return 0.0
