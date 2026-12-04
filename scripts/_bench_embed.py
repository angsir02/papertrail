# -*- coding: utf-8 -*-
"""测 bge-m3 编码吞吐：区分模型加载 / 纯计算，比较 batch 大小与长度。"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import torch
import embedding

t0 = time.time()
embedding.load()
t_load = time.time() - t0
print(f"模型加载: {t_load:.1f}s  vram={torch.cuda.memory_allocated()/2**30:.2f}GB")

sample = ("We suspect that for large values of dk, the dot products grow large in magnitude, pushing "
          "the softmax function into regions where it has extremely small gradients. To counteract this "
          "effect, we scale the dot products by 1/sqrt(dk). ") * 6
print("样本长度(字符):", len(sample), " tokens≈", embedding.count_tokens(sample))

for bs in (4, 8, 12, 16, 24):
    texts = [sample] * bs
    try:
        embedding.encode(texts[:2], batch_size=2)      # 预热
        t0 = time.time()
        d, s = embedding.encode(texts, batch_size=bs)
        dt = time.time() - t0
        print(f"batch={bs:2d}  总耗时 {dt:5.2f}s  单块 {dt/bs*1000:6.0f}ms  "
              f"吞吐 {bs/dt:5.2f} 块/s  vram={torch.cuda.max_memory_allocated()/2**30:.2f}GB")
    except RuntimeError as e:
        print(f"batch={bs:2d}  OOM/错误: {str(e)[:80]}")
        torch.cuda.empty_cache()

# 密/稀分开计时
texts = [sample] * 8
t0 = time.time(); embedding.encode(texts, batch_size=8, want_sparse=False); print(f"只算稠密: {time.time()-t0:.2f}s")
t0 = time.time(); embedding.encode(texts, batch_size=8, want_sparse=True); print(f"稠密+稀疏: {time.time()-t0:.2f}s")
