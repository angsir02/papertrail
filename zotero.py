# -*- coding: utf-8 -*-
"""从 Zotero 本地库读取论文元数据 + PDF 路径（只读：复制一份 sqlite 再读，不动原库）。"""
import os
import re
import shutil
import sqlite3
import tempfile
from pathlib import Path

import config

DEFAULT_ZOTERO_DIR = config.ZOTERO_DIR

FIELDS = ("title", "date", "publicationTitle", "proceedingsTitle",
          "journalAbbreviation", "DOI", "abstractNote")


def _copy_db(src_dir):
    if not src_dir:
        raise FileNotFoundError("还没配置 ZOTERO_DIR，请在 .env 里填 Zotero 数据目录"
                                "（形如 ...\\Zotero\\ 或 ...\\zotero_data）")
    tmp = tempfile.mkdtemp(prefix="zot_probe_")
    src = Path(src_dir)
    got = False
    for f in ("zotero.sqlite", "zotero.sqlite-wal", "zotero.sqlite-shm"):
        p = src / f
        if p.exists():
            shutil.copy2(p, os.path.join(tmp, f))
            got = True
    if not got:
        raise FileNotFoundError(f"找不到 zotero.sqlite: {src_dir}")
    return tmp


def _year(date_str):
    if not date_str:
        return None
    m = re.search(r"(19|20)\d{2}", str(date_str))
    return int(m.group(0)) if m else None


def list_items(zotero_dir=DEFAULT_ZOTERO_DIR):
    """返回 [{title, authors, year, venue, doi, pdf_path, zotero_key, item_type}]"""
    tmp = _copy_db(zotero_dir)
    storage_root = Path(zotero_dir) / "storage"
    try:
        con = sqlite3.connect(os.path.join(tmp, "zotero.sqlite"))
        con.row_factory = sqlite3.Row
        cur = con.cursor()

        items = cur.execute("""
          SELECT i.itemID, it.typeName FROM items i
          JOIN itemTypes it ON it.itemTypeID = i.itemTypeID
          WHERE it.typeName NOT IN ('attachment','note','annotation')
        """).fetchall()

        out = []
        for it in items:
            fid = it["itemID"]
            fmap = {}
            for r in cur.execute("""
                SELECT f.fieldName, v.value FROM itemData d
                JOIN fields f ON f.fieldID = d.fieldID
                JOIN itemDataValues v ON v.valueID = d.valueID
                WHERE d.itemID = ?
            """, (fid,)):
                fmap[r["fieldName"]] = r["value"]

            creators = []
            for r in cur.execute("""
                SELECT c.firstName, c.lastName FROM itemCreators ic
                JOIN creators c ON c.creatorID = ic.creatorID
                WHERE ic.itemID = ? ORDER BY ic.orderIndex
            """, (fid,)):
                name = " ".join(x for x in (r["firstName"], r["lastName"]) if x)
                if name:
                    creators.append(name)

            pdf = None
            for r in cur.execute("""
                SELECT ai.key AS akey, a.path FROM itemAttachments a
                JOIN items ai ON ai.itemID = a.itemID
                WHERE a.parentItemID = ? AND a.contentType = 'application/pdf'
            """, (fid,)):
                raw = (r["path"] or "").replace("storage:", "")
                cand = storage_root / r["akey"] / raw
                if cand.exists():
                    pdf = str(cand)
                    break

            if not pdf:
                continue

            venue = (fmap.get("publicationTitle") or fmap.get("proceedingsTitle")
                     or fmap.get("journalAbbreviation"))
            out.append({
                "title": fmap.get("title") or Path(pdf).stem,
                "authors": ", ".join(creators[:6]) + (" 等" if len(creators) > 6 else ""),
                "year": _year(fmap.get("date")),
                "venue": venue,
                "doi": fmap.get("DOI"),
                "abstract": (fmap.get("abstractNote") or "")[:2000],
                "pdf_path": pdf,
                "zotero_key": f"{fid}",
                "item_type": it["typeName"],
            })
        con.close()
        out.sort(key=lambda x: (x["year"] or 0, x["title"]))
        return out
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    xs = list_items()
    print(f"共 {len(xs)} 篇")
    for x in xs:
        print(f"  {x['year']}  {x['title'][:70]}  <- {Path(x['pdf_path']).name[:40]}")
