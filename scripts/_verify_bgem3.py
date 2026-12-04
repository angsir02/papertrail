# -*- coding: utf-8 -*-
"""验证本机 bge-m3 能否在不装 FlagEmbedding 的情况下直接产出 稠密 + 稀疏 向量。"""
import os, sys, time, json
import torch
from transformers import AutoTokenizer, AutoModel

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

MODEL = config.EMBED_MODEL_PATH
if not MODEL:
    sys.exit("请先在 .env 里设置 EMBED_MODEL_PATH 指向 bge-m3 目录")

t0 = time.time()
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModel.from_pretrained(MODEL, torch_dtype=torch.float16).cuda().eval()
print(f"[load] {time.time()-t0:.1f}s  dtype=fp16  vram={torch.cuda.memory_allocated()/2**30:.2f}GB")

# 稀疏头：sparse_linear.pt 就是一个 Linear(hidden,1)
sd = torch.load(os.path.join(MODEL, "sparse_linear.pt"), map_location="cpu", weights_only=False)
print("[sparse_linear] keys=", list(sd.keys()), {k: tuple(v.shape) for k, v in sd.items()})
w = sd["weight"].cuda().to(torch.float16)  # (1,1024)
b = sd["bias"].cuda().to(torch.float16) if "bias" in sd else None

texts = [
    "The attention mechanism computes a weighted sum of values.",
    "Scaled dot-product attention divides the dot products by the square root of d_k.",
    "I like to eat apples and oranges in the morning.",
]

t0 = time.time()
enc = tok(texts, padding=True, truncation=True, max_length=512, return_tensors="pt").to("cuda")
with torch.no_grad():
    out = model(**enc)
H = out.last_hidden_state                     # (B,L,1024)
dense = H[:, 0]                               # CLS pooling
dense = torch.nn.functional.normalize(dense.float(), p=2, dim=1)
print(f"[encode] {time.time()-t0:.2f}s  dense={tuple(dense.shape)}")

sim = dense @ dense.T
print("[dense cosine]")
print(sim.cpu().numpy().round(3))

# 稀疏：relu(W·H) 再按 token 取 max（BGE-M3 官方做法）
with torch.no_grad():
    lex = torch.relu(H @ w.T).squeeze(-1)     # (B,L)
    if b is not None:
        lex = torch.relu(H @ w.T + b).squeeze(-1)
ids = enc["input_ids"]
for i in range(len(texts)):
    m = enc["attention_mask"][i].bool()
    vals, pos = lex[i][m].topk(min(5, int(m.sum())))
    pairs = [(tok.decode([int(ids[i][p])]).strip(), round(float(v), 3)) for v, p in zip(vals, pos)]
    print(f"[sparse {i}] {pairs}")

print(f"[vram] peak={torch.cuda.max_memory_allocated()/2**30:.2f}GB")
