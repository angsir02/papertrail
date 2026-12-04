# -*- coding: utf-8 -*-
"""测重排吞吐：不同候选数 / batch 大小的耗时。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch, reranker

q = "Why is the attention score scaled by sqrt(dk)?"
passage = ("We suspect that for large values of dk, the dot products grow large in magnitude, pushing "
           "the softmax function into regions where it has extremely small gradients. To counteract "
           "this effect, we scale the dot products by 1/sqrt(dk). ") * 4

t0 = time.time()
reranker.load()
print(f"加载 {time.time()-t0:.1f}s  ok={reranker.available()}  vram={torch.cuda.memory_allocated()/2**30:.2f}GB")

for n, bs in [(10, 4), (10, 10), (20, 8), (20, 20), (30, 12)]:
    docs = [passage] * n
    reranker.score(q, docs[:2], batch_size=2)          # 预热
    t0 = time.time()
    reranker.score(q, docs, batch_size=bs)
    dt = time.time() - t0
    print(f"候选 {n:2d} batch={bs:2d}  {dt:5.2f}s  单对 {dt/n*1000:5.0f}ms  "
          f"vram={torch.cuda.max_memory_allocated()/2**30:.2f}GB")
