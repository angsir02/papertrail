# -*- coding: utf-8 -*-
"""从 Zotero 批量导入论文并完成入库（解析 + 分块 + 向量化）。

用法：
  python scripts/import_zotero.py                # 全部
  python scripts/import_zotero.py --limit 2      # 只做前 2 篇（调试）
  python scripts/import_zotero.py --only BERT    # 标题包含 BERT
  python scripts/import_zotero.py --force        # 已 ready 的重跑
"""
import argparse
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import auth
import db
import ingest
import zotero


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--only", type=str, default="")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--zotero-dir", type=str, default=zotero.DEFAULT_ZOTERO_DIR)
    args = ap.parse_args()

    db.init_db()
    uid = auth.ensure_bootstrap_user()

    items = zotero.list_items(args.zotero_dir)
    if args.only:
        items = [x for x in items if args.only.lower() in x["title"].lower()]
    if args.limit:
        items = items[:args.limit]

    print(f"准备导入 {len(items)} 篇\n" + "=" * 70)
    t_all = time.time()
    ok = fail = skip = 0
    stats = []
    for i, it in enumerate(items, 1):
        print(f"[{i}/{len(items)}] {it['year']} {it['title'][:64]}")
        doc_id, existed = ingest.register_document(
            uid, it["pdf_path"], title=it["title"], authors=it["authors"],
            pub_year=it["year"], venue=it["venue"], doi=it["doi"])
        if existed and not args.force:
            row = db.query("SELECT status FROM documents WHERE id=%s", (doc_id,), one=True)
            if row and row["status"] == "ready":
                print("    跳过（已入库）")
                skip += 1
                continue
        r = ingest.process(doc_id, force=args.force, verbose=False)
        if r.get("ok"):
            ok += 1
            stats.append((it["title"], r))
            print(f"    ✔ {r['pages']}页 {r['chunks']}块  解析{r['parse_s']}s "
                  f"向量化{r['embed_s']}s ({r['embed_per_s']}块/s) 共{r['total_s']}s")
        else:
            fail += 1
            print(f"    ✘ {r.get('error')}")

    print("=" * 70)
    print(f"完成：成功 {ok} / 跳过 {skip} / 失败 {fail}，总耗时 {time.time()-t_all:.1f}s")
    if stats:
        tot_chunks = sum(s[1]["chunks"] for s in stats)
        tot_embed = sum(s[1]["embed_s"] for s in stats)
        print(f"累计 {tot_chunks} 块，向量化纯耗时 {tot_embed:.1f}s "
              f"（{tot_chunks/max(tot_embed,1e-6):.2f} 块/s）")
    print("\n库统计：")
    for r in db.query("SELECT status, COUNT(*) c FROM documents GROUP BY status"):
        print(f"  {r['status']}: {r['c']}")


if __name__ == "__main__":
    main()
