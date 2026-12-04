# -*- coding: utf-8 -*-
"""融合策略对比实验：RRF 权重 / IDF 开关 / RRF k 值。

一次性把索引和题型 gold 算好，然后只换参数跑检索，避免重复加载模型。
"""
import itertools
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import db
import retrieval
from scripts.eval_retrieval import load_questions, resolve_doc, gold_pages, hit_of


def run(qs, scope, k=5):
    cross = scope == "cross"
    ans = []
    for q in qs:
        doc = resolve_doc(q["doc"])
        if not doc:
            continue
        gold = gold_pages(doc["id"], q["anchors"]) if q["anchors"] else []
        if q["anchors"] and not gold:
            continue
        if not q["expect_abstain"]:
            ans.append((q, doc, gold))
    n = len(ans)
    hit = 0
    mrr = 0.0
    t0 = time.time()
    for q, doc, gold in ans:
        doc_ids = None if cross else [doc["id"]]
        res = retrieval.retrieve(q["question"], document_ids=doc_ids, mode="hybrid", top_k=k)
        h, rank = hit_of(res["items"], gold, doc["id"], cross)
        if h:
            hit += 1
            mrr += 1 / rank
    dt = (time.time() - t0) / max(n, 1)
    return hit / n, mrr / n, dt, n


def main():
    qs = load_questions()
    retrieval.build()
    print(f"索引 {retrieval.stats()['chunks']} 块\n")

    grid = []
    for idf in (True, False):
        for dw, sw in [(1.0, 0.0), (1.0, 0.3), (1.0, 0.5), (1.0, 0.7), (1.0, 1.0), (1.0, 1.5)]:
            for rk in (20, 60):
                grid.append((idf, dw, sw, rk))

    print(f"{'IDF':5s} {'dense_w':>8s} {'sparse_w':>9s} {'rrf_k':>6s} | "
          f"{'单文档 R@5':>11s} {'MRR':>7s} | {'跨文档 R@5':>11s} {'MRR':>7s}")
    print("-" * 78)
    best = []
    for idf, dw, sw, rk in grid:
        config.SPARSE_IDF = idf
        config.DENSE_WEIGHT = dw
        config.SPARSE_WEIGHT = sw
        config.RRF_K = rk
        if sw == 0.0:
            # 等价于纯 dense，只算一次
            if rk != 60:
                continue
            r1 = run(qs, "single")
            r2 = run(qs, "cross")
        else:
            r1 = run(qs, "single")
            r2 = run(qs, "cross")
        print(f"{str(idf):5s} {dw:8.2f} {sw:9.2f} {rk:6d} | "
              f"{r1[0]:11.3f} {r1[1]:7.3f} | {r2[0]:11.3f} {r2[1]:7.3f}")
        best.append((r1[0] + r2[0], idf, dw, sw, rk, r1, r2))

    best.sort(key=lambda x: -x[0])
    print("\n按「单文档+跨文档召回之和」排序前 5：")
    for b in best[:5]:
        print(f"  IDF={b[1]} dense_w={b[2]} sparse_w={b[3]} rrf_k={b[4]}  "
              f"单 {b[5][0]:.3f}/{b[5][1]:.3f}  跨 {b[6][0]:.3f}/{b[6][1]:.3f}")


if __name__ == "__main__":
    main()
