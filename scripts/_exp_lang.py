# -*- coding: utf-8 -*-
"""验证猜想：中文提问 → 英文论文时，稀疏检索是否因为字面不重合而失效。

做法：同一批题，各准备中文版和英文版问法，比较 dense / sparse / hybrid 三种召回。
"""
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import retrieval
from scripts.eval_retrieval import load_questions, resolve_doc, gold_pages, hit_of

# 中文题 -> 英文同义问法
EN = {
    "q01": "Why are the dot products in scaled dot-product attention divided by the square root of dk?",
    "q02": "How many parallel attention heads does the Transformer base model use?",
    "q04": "How many identical layers are stacked in the encoder and decoder?",
    "q05": "What optimizer and learning rate schedule were used for training?",
    "q09": "What are the two pre-training objectives of BERT?",
    "q10": "What fraction of tokens is masked during masked language model pre-training?",
    "q13": "How many parameters does GPT-3 have and how many tokens was it trained on?",
    "q16": "What is the key idea of LoRA and how does it reduce trainable parameters?",
    "q17": "What rank r does LoRA use in its experiments?",
    "q20": "What are the two components of RAG and how do they interact?",
    "q21": "What is the difference between RAG-Sequence and RAG-Token?",
    "q23": "What is chain-of-thought prompting and on which benchmark did it help?",
    "q27": "Which tasks was ReAct evaluated on?",
    "q29": "What are the three key innovations of QLoRA?",
}


def measure(qs, use_en, scope, modes):
    cross = scope == "cross"
    rows = []
    for q in qs:
        if q["id"] not in EN or q["expect_abstain"]:
            continue
        doc = resolve_doc(q["doc"])
        if not doc:
            continue
        gold = gold_pages(doc["id"], q["anchors"]) if q["anchors"] else []
        if not gold:
            continue
        text = EN[q["id"]] if use_en else q["question"]
        rec = {"id": q["id"]}
        for m in modes:
            res = retrieval.retrieve(text, document_ids=None if cross else [doc["id"]],
                                     mode=m, top_k=5)
            hit, rank = hit_of(res["items"], gold, doc["id"], cross)
            rec[m] = (hit, rank)
        rows.append(rec)
    out = {}
    for m in modes:
        n = len(rows)
        out[m] = (sum(1 for r in rows if r[m][0]) / max(n, 1),
                  sum(1 / r[m][1] for r in rows if r[m][1]) / max(n, 1))
    return out, len(rows)


def main():
    qs = load_questions()
    retrieval.build()
    config.SPARSE_IDF = True
    config.DENSE_WEIGHT = 1.0
    config.SPARSE_WEIGHT = 1.0
    modes = ["dense", "sparse", "hybrid"]
    print(f"索引 {retrieval.stats()['chunks']} 块  对比题数 {len(EN)}\n")
    print(f"{'提问语言':10s} {'范围':8s} {'模式':8s} {'Recall@5':>9s} {'MRR':>7s}")
    print("-" * 48)
    for scope in ("single", "cross"):
        for use_en in (False, True):
            res, n = measure(qs, use_en, scope, modes)
            for m in modes:
                print(f"{'英文问' if use_en else '中文问':10s} "
                      f"{'跨文档' if scope == 'cross' else '单文档':8s} {m:8s} "
                      f"{res[m][0]:9.3f} {res[m][1]:7.3f}")
            print()


if __name__ == "__main__":
    main()
