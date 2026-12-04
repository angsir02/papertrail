# -*- coding: utf-8 -*-
"""检索与拒答评估。

ground truth 不靠记忆：每题带锚点句，去真实页面文本里定位 gold 页码，
命中不了会直接报「锚点未命中」并排除出指标，避免用错标准算指标。

用法：
  python scripts/eval_retrieval.py                       # 单文档 + 跨文档
  python scripts/eval_retrieval.py --scope single
  python scripts/eval_retrieval.py --modes dense,hybrid,hybrid_rerank
  python scripts/eval_retrieval.py --llm 6               # 再让 LLM 真答 6 道
"""
import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import config
import db
import rag
import retrieval

QFILE = config.ROOT / "eval" / "questions.jsonl"
OUT = config.ROOT / "eval" / "report.json"


def load_questions():
    rows = []
    for ln in Path(QFILE).read_text(encoding="utf-8").splitlines():
        ln = ln.strip()
        if ln:
            rows.append(json.loads(ln))
    return rows


def resolve_doc(doc_key):
    rows = db.query("SELECT id, title FROM documents WHERE status='ready'")
    key = doc_key.strip().lower()
    for pred in (lambda t: t == key,
                 lambda t: t.startswith(key),
                 lambda t: key in t):
        cands = [r for r in rows if pred(r["title"].lower())]
        if cands:
            cands.sort(key=lambda r: len(r["title"]))
            return cands[0]
    return None


def _norm(s):
    """压掉所有空白并小写。PDF 抽出的文本常把一句话折成多行（token,\\nsegment），
    锚点若按空格写就会假失败，所以两侧都先归一化。"""
    return re.sub(r"\s+", " ", s).strip().lower()


def gold_pages(doc_id, anchors):
    pages = db.query("SELECT page_number, content FROM pages WHERE document_id=%s "
                     "ORDER BY page_number", (doc_id,))
    needles = [_norm(a) for a in anchors]
    hit = set()
    for p in pages:
        hay = _norm(p["content"])
        if all(n in hay for n in needles):
            hit.add(p["page_number"])
    return sorted(hit)


def hit_of(items, gold, doc_id, cross):
    """返回 (是否命中, 名次)。cross=True 时必须论文和页码都对上。"""
    if not gold:
        return None, None
    g = set(gold)
    for rank, it in enumerate(items, 1):
        if cross and it["document_id"] != doc_id:
            continue
        if set(range(it["page_start"], it["page_end"] + 1)) & g:
            return True, rank
    return False, None


def evaluate(qs, scope, modes, k):
    cross = scope == "cross"
    results = []
    print(f"\n########## 范围：{'跨全部文档' if cross else '限定单篇文档'} ##########")
    head = f"{'题号':5s} {'类型':13s} {'gold':16s} "
    print(head + " ".join(f"{m[:15]:>15s}" for m in modes))
    print("-" * (len(head) + 16 * len(modes)))

    for q in qs:
        doc = resolve_doc(q["doc"])
        if not doc:
            print(f"{q['id']:5s} 跳过：找不到文档 {q['doc'][:40]}")
            continue
        gold = gold_pages(doc["id"], q["anchors"]) if q["anchors"] else []
        if q["anchors"] and not gold:
            print(f"{q['id']:5s} ⚠ 锚点未命中，已排除出指标：{q['anchors']}")
            continue

        row = {"id": q["id"], "type": q["type"], "doc": doc["title"],
               "doc_id": doc["id"], "question": q["question"],
               "gold_pages": gold, "expect_abstain": q["expect_abstain"], "modes": {}}
        cells = []
        for m in modes:
            doc_ids = None if cross else [doc["id"]]
            t0 = time.time()
            res = retrieval.retrieve(q["question"], document_ids=doc_ids,
                                     mode=m, top_k=k)
            items = res["items"]
            hit, rank = hit_of(items, gold, doc["id"], cross)
            top = round(items[0]["score"], 4) if items else None
            row["modes"][m] = {
                "hit": hit, "rank": rank, "top_score": top,
                "doc_pages": [(it["document_title"][:24], it["page_start"]) for it in items],
                "elapsed": round(time.time() - t0, 3),
                "chunk_ids": [it["chunk_id"] for it in items],
            }
            cell = "—" if hit is None else ("✔p%d" % rank if hit else "✘")
            cells.append(f"{cell:>6s} s={top if top is not None else '—':<7}")
        results.append(row)
        gs = ",".join(map(str, gold[:4])) + ("…" if len(gold) > 4 else "") if gold else "应拒答"
        print(f"{q['id']:5s} {q['type']:13s} {gs:16s} " + " ".join(f"{c:>15s}" for c in cells))

    ans = [r for r in results if not r["expect_abstain"] and r["gold_pages"]]
    una = [r for r in results if r["expect_abstain"]]
    summary = {}
    print()
    for m in modes:
        n = max(len(ans), 1)
        hit = sum(1 for r in ans if r["modes"][m]["hit"])
        mrr = sum(1 / r["modes"][m]["rank"] for r in ans if r["modes"][m]["rank"]) / n
        avg = sum(r["modes"][m]["elapsed"] for r in results) / max(len(results), 1)
        summary[m] = {"answerable": len(ans),
                      f"recall@{k}": round(hit / n, 4),
                      "mrr": round(mrr, 4),
                      "avg_seconds": round(avg, 3)}
        print(f"  {m:15s} Recall@{k}={hit}/{len(ans)}={hit/n:.3f}  MRR={mrr:.3f}  "
              f"平均 {avg*1000:.0f}ms")

    # 拒答阈值校准（只有带重排的模式分数可比；auto 默认也带重排）
    smode = next((m for m in modes if m.endswith("_rerank")), None) or \
            ("auto" if "auto" in modes else None)
    calib = None
    if smode:
        pos = [r["modes"][smode]["top_score"] for r in ans
               if r["modes"][smode]["top_score"] is not None]
        neg = [r["modes"][smode]["top_score"] for r in una
               if r["modes"][smode]["top_score"] is not None]
        if pos and neg:
            best = None
            for i in range(0, 1001):
                thr = i / 1000
                tpr = sum(1 for s in pos if s >= thr) / len(pos)
                tnr = sum(1 for s in neg if s < thr) / len(neg)
                f1 = 2 * tpr * tnr / (tpr + tnr) if (tpr + tnr) else 0
                if best is None or f1 > best[1]:
                    best = (thr, f1, tpr, tnr)
            calib = {"best_threshold": best[0], "answer_rate": round(best[2], 3),
                     "abstain_rate": round(best[3], 3), "balanced": round(best[1], 3),
                     "current": config.ABSTAIN_SCORE,
                     "positive_scores": sorted(round(x, 4) for x in pos),
                     "negative_scores": sorted(round(x, 4) for x in neg)}
            print(f"  拒答阈值：最佳 {best[0]:.3f}（答对率 {best[2]:.2f}／拒答率 {best[3]:.2f}）"
                  f"，当前配置 {config.ABSTAIN_SCORE}")
            print(f"    可答题最低分 {min(pos):.4f}｜不可答题最高分 {max(neg):.4f}")
    return {"scope": scope, "summary": summary, "abstain": calib, "questions": results}


def run_llm_check(qs, n):
    print("\n########## LLM 真答检查 ##########")
    uid = db.query("SELECT id FROM users LIMIT 1", one=True)["id"]
    out_rows = []
    for q in qs[:n]:
        doc = resolve_doc(q["doc"])
        if not doc:
            continue
        gold = gold_pages(doc["id"], q["anchors"]) if q["anchors"] else []
        t0 = time.time()
        out = rag.answer(q["question"], uid, [doc["id"]])
        pages = [c["pageNumber"] for c in out["citations"]]
        if q["expect_abstain"]:
            ok = out["abstained"]
        else:
            ok = (not out["abstained"]) and bool(set(pages) & set(gold))
        out_rows.append({"id": q["id"], "question": q["question"], "gold": gold,
                         "answer": out["answer"], "abstained": out["abstained"],
                         "uncited": out["uncited"], "citation_pages": pages,
                         "invalid": out["invalid_citations"], "ok": ok,
                         "elapsed": round(time.time() - t0, 2)})
        mark = "✔" if ok else ("拒答" if out["abstained"] else "✘")
        print(f"{q['id']} {mark} gold={gold} 引用页={pages} "
              f"{'【无引用】' if out['uncited'] else ''} {out_rows[-1]['elapsed']}s")
        print("    " + out["answer"][:200].replace("\n", " "))
    okn = sum(1 for r in out_rows if r["ok"])
    print(f"\n  真答合格 {okn}/{len(out_rows)}")
    return out_rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--scope", default="both", choices=["single", "cross", "both"])
    ap.add_argument("--modes", default="dense,hybrid,hybrid_rerank")
    ap.add_argument("--llm", type=int, default=0)
    ap.add_argument("--out", default="")
    args = ap.parse_args()

    qs = load_questions()
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]
    retrieval.build()
    st = retrieval.stats()
    print(f"索引：{st['chunks']} 块 / {st['documents']} 篇 / 稠密矩阵 {st['dense_matrix_mb']}MB "
          f"/ 稀疏词项 {st['vocab_terms']}")

    report = {"generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
              "index": st, "top_k": args.k, "runs": []}
    if args.scope in ("single", "both"):
        report["runs"].append(evaluate(qs, "single", modes, args.k))
    if args.scope in ("cross", "both"):
        report["runs"].append(evaluate(qs, "cross", modes, args.k))

    if args.llm:
        report["llm_check"] = run_llm_check(qs, args.llm)

    out_path = Path(args.out) if args.out else OUT
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n报告已写入 {out_path}")


if __name__ == "__main__":
    main()
