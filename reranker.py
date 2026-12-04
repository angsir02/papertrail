# -*- coding: utf-8 -*-
"""bge-reranker-large 精排。

注意：本机没装 sentencepiece，reranker 目录里也没有 tokenizer.json，
无法用 AutoTokenizer 直接加载。但 reranker 与 bge-m3 同为 XLM-R、词表 250002 完全一致，
因此直接复用 bge-m3 的快分词器（已在本机验证可加载）。
"""
import threading
import torch
from transformers import AutoModelForSequenceClassification

import config
import embedding

_lock = threading.Lock()
_st = {"model": None, "tok": None, "device": "cpu", "ok": False, "err": None}


def load():
    with _lock:
        if _st["model"] is not None or _st["err"]:
            return _st
        try:
            dev = "cuda" if (config.RERANK_DEVICE == "cuda" and torch.cuda.is_available()) else "cpu"
            tok = embedding.load()["tok"]          # 复用 bge-m3 的 XLMRobertaTokenizerFast
            model = AutoModelForSequenceClassification.from_pretrained(
                config.RERANK_MODEL_PATH, dtype=torch.float16)
            model = model.to(dev).eval()
            _st.update(model=model, tok=tok, device=dev, ok=True)
        except Exception as e:                      # 降级：不重排而不是整体崩
            _st.update(err=f"{type(e).__name__}: {e}")
        return _st


def available():
    return load()["ok"]


def is_loaded():
    """不触发加载，只回答「现在加载了没有」。健康检查用它，避免把 18 秒的模型加载
    塞进启动路径。"""
    return _st["model"] is not None or bool(_st["err"])


def state():
    return {"loaded": is_loaded(), "ok": _st["ok"], "error": _st["err"]}


def score(query, passages, batch_size=4, max_length=512):
    """返回每个 passage 的相关性分数（logits 的 sigmoid，0~1）。"""
    st = load()
    if not st["ok"] or not passages:
        return [0.0] * len(passages)
    tok, model, dev = st["tok"], st["model"], st["device"]
    out = []
    for i in range(0, len(passages), batch_size):
        batch = passages[i:i + batch_size]
        enc = tok([query] * len(batch), batch, padding=True, truncation=True,
                  max_length=max_length, return_tensors="pt").to(dev)
        with torch.no_grad():
            logits = model(**enc).logits.view(-1).float()
        out.extend(torch.sigmoid(logits).cpu().tolist())
    return out


def vram_gb():
    st = load()
    return round(torch.cuda.memory_allocated() / 2 ** 30, 2) if st["ok"] else 0.0
