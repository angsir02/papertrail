# -*- coding: utf-8 -*-
"""测精排的收益与代价：dense / dense_rerank(N=6/8/12) 的质量与延迟。"""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import retrieval
from scripts.eval_retrieval import load_questions, resolve_doc, gold_pages, hit_of

CASES = [("dense", 0), ("dense_rerank", 6), ("dense_rerank", 8), ("dense_rerank", 12)]


def main():
    qs = load_questions()
    retrieval.build()
    rows = []
    for q in qs:
        if q["expect_abstain"]:
            continue
        doc = resolve_doc(q["doc"])
        if not doc:
            continue
        gold = gold_pages(doc["id"], q["anchors"]) if q["anchors"] else []
        if not gold:
            continue
        rows.append((q, doc, gold))
    print(f"题数 {len(rows)}  索引 {retrieval.stats()['chunks']} 块\n")
    print(f"{'配置':22s} {'Recall@5':>9s} {'MRR':>7s} {'top1正确':>9s} {'平均延迟':>9s}")
    print("-" * 62)
    for mode, n in CASES:
        config.RERANK_TOP_N = n or config.RERANK_TOP_N
        hit = mrr = top1 = 0
        times = []
        for q, doc, gold in rows:
            t0 = time.time()
            res = retrieval.retrieve(q["question"], document_ids=[doc["id"]],
                                     mode=mode, top_k=5)
            times.append(time.time() - t0)
            h, rank = hit_of(res["items"], gold, doc["id"], False)
            if h:
                hit += 1
                mrr += 1 / rank
            if rank == 1:
                top1 += 1
        nq = len(rows)
        label = f"{mode}" + (f"(N={n})" if n else "")
        print(f"{label:22s} {hit/nq:9.3f} {mrr/nq:7.3f} {top1/nq:9.3f} "
              f"{sum(times)/nq:8.2f}s")


if __name__ == "__main__":
    main()
