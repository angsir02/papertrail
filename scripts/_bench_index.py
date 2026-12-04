# -*- coding: utf-8 -*-
"""量「个人规模要不要向量库」：索引装载耗时、纯检索耗时、内存与磁盘占用。"""
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import db
import embedding
import retrieval


def main():
    t0 = time.time()
    idx = retrieval.build()
    build_s = time.time() - t0
    n = idx.size()
    print(f"索引装载：{build_s:.2f}s  {n} 块 / {len(idx.doc_meta)} 篇")
    print(f"  稠密矩阵 {idx.dense.nbytes/2**20:.2f} MB  ({idx.dense.shape})")
    print(f"  稀疏倒排 {len(idx.inverted)} 个词项，"
          f"{sum(len(v) for v in idx.inverted.values())} 个 (块,权重) 对")

    qs = ["为什么注意力分数要除以 sqrt(dk)?",
          "What is the difference between RAG-Sequence and RAG-Token?",
          "LoRA 的秩 r 取多少？",
          "How many parameters does GPT-3 have?"]
    vecs = [embedding.encode_query(q)[0] for q in qs]

    # 纯矩阵检索（不含查询编码）
    ts = []
    for v in vecs * 5:
        t0 = time.time()
        _ = idx.dense @ v
        ts.append(time.time() - t0)
    print(f"  纯稠密检索（{n}×1024 矩阵 × 向量）：平均 {np.mean(ts)*1000:.2f} ms")

    # 全流程（含 bge-m3 查询编码）
    ts = []
    for q in qs * 3:
        t0 = time.time()
        retrieval.retrieve(q, mode="dense", top_k=6)
        ts.append(time.time() - t0)
    print(f"  检索全流程（含查询编码）：平均 {np.mean(ts)*1000:.1f} ms")

    # 磁盘占用
    rows = db.query("""
        SELECT table_name AS t,
               ROUND((data_length+index_length)/1024/1024, 2) AS mb,
               table_rows AS rows_n
        FROM information_schema.tables
        WHERE table_schema=%s ORDER BY (data_length+index_length) DESC
    """, (config.DB["database"],))
    print("\nMySQL 表体积：")
    tot = 0
    for r in rows:
        print(f"  {r['t']:18s} {r['mb']:8.2f} MB   ~{r['rows_n']} 行")
        tot += r["mb"] or 0
    print(f"  {'合计':18s} {tot:8.2f} MB")

    # 如果换 Milvus，至少要额外传多少向量
    print(f"\n稠密向量原始体积 {n*1024*4/2**20:.1f} MB，"
          f"平均每块 {n and 1024*4/1024:.0f} KB")


if __name__ == "__main__":
    main()
