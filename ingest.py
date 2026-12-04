# -*- coding: utf-8 -*-
"""入库流水线：解析 PDF -> 存页 -> 分块 -> 向量化 -> 写 chunks -> 更新状态。"""
import hashlib
import shutil
import time
from pathlib import Path

import config
import db
import pdf_parse
import chunker
import embedding
import retrieval


def sha256_file(path, block=1 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(block), b""):
            h.update(b)
    return h.hexdigest()


def register_document(user_id, src_path, title=None, authors=None, pub_year=None,
                      venue=None, doi=None):
    """登记一篇 PDF：算哈希、拷贝进私有存储、建 documents 记录。返回 (doc_id, 是否已存在)。"""
    src = Path(src_path)
    fhash = sha256_file(src)
    exist = db.query("SELECT id, status FROM documents WHERE user_id=%s AND file_hash=%s",
                     (user_id, fhash), one=True)
    if exist:
        return exist["id"], True

    doc_id = db.new_id()
    ext = src.suffix.lower() or ".pdf"
    dest_dir = config.STORAGE_DIR / user_id / doc_id
    dest_dir.mkdir(parents=True, exist_ok=True)
    dest = dest_dir / (f"paper{ext}")
    shutil.copy2(src, dest)

    db.execute(
        "INSERT INTO documents (id,user_id,title,authors,pub_year,venue,doi,"
        "storage_path,file_hash,file_size,status,embedding_model) "
        "VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,'uploaded',%s)",
        (doc_id, user_id, title or src.stem, authors, pub_year, venue, doi,
         str(dest), fhash, src.stat().st_size, config.EMBED_MODEL_NAME))
    return doc_id, False


def process(doc_id, force=False, batch_size=12, verbose=True):
    """解析 + 向量化。返回结果 dict。"""
    doc = db.query("SELECT * FROM documents WHERE id=%s", (doc_id,), one=True)
    if not doc:
        return {"ok": False, "error": "document not found"}
    if doc["status"] == "ready" and not force:
        return {"ok": True, "skipped": True, "chunks": doc["chunk_count"]}

    t_all = time.time()
    db.execute("UPDATE documents SET status='processing', error_message=NULL WHERE id=%s", (doc_id,))
    try:
        src = doc["storage_path"]
        if not Path(src).exists():
            raise FileNotFoundError(f"文件不存在: {src}")

        t0 = time.time()
        ext = pdf_parse.extract(src, max_pages=config.MAX_PDF_PAGES)
        parse_s = time.time() - t0
        if ext["page_count"] == 0:
            raise ValueError("PDF 结构损坏：能打开但读到 0 页（不是扫描件问题，文件本身不完整）")
        if pdf_parse.looks_scanned(ext):
            raise ValueError(f"文本层过少（{ext['total_chars']} 字符 / {ext['page_count']} 页），"
                             f"可能是扫描件，MVP 不支持 OCR")

        pages = ext["pages"]
        chunks = chunker.chunk_pages(pages)
        if not chunks:
            raise ValueError("未能切出有效文本块（页面可能是纯图表）")

        # 清旧数据（幂等重跑）
        db.execute("DELETE FROM chunks WHERE document_id=%s", (doc_id,))
        db.execute("DELETE FROM pages WHERE document_id=%s", (doc_id,))

        db.executemany(
            "INSERT INTO pages (document_id,page_number,content,char_count) VALUES (%s,%s,%s,%s)",
            [(doc_id, p["page_number"], p["content"], p["chars"]) for p in pages])

        # 向量化
        t0 = time.time()
        texts = [c["content"] for c in chunks]
        dense_all, sparse_all = [], []
        for i in range(0, len(texts), batch_size):
            d, s = embedding.encode(texts[i:i + batch_size],
                                    batch_size=batch_size, max_length=512)
            dense_all.append(d)
            sparse_all.extend(s)
            if verbose:
                print(f"    embed {min(i + batch_size, len(texts))}/{len(texts)}", end="\r", flush=True)
        import numpy as np
        dense_np = np.vstack(dense_all)
        embed_s = time.time() - t0
        if verbose:
            print(" " * 40, end="\r")

        rows = []
        for c, dv, sv in zip(chunks, dense_np, sparse_all):
            rows.append((db.new_id(), doc_id, doc["user_id"], c["chunk_index"],
                         c["page_start"], c["page_end"], c["content"], c["tokens"],
                         embedding.dense_to_blob(dv), embedding.sparse_to_json(sv)))
        db.executemany(
            "INSERT INTO chunks (id,document_id,user_id,chunk_index,page_start,page_end,"
            "content,token_count,dense,sparse) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)", rows)

        db.execute(
            "UPDATE documents SET status='ready', page_count=%s, chunk_count=%s, "
            "text_chars=%s, embedding_model=%s, error_message=NULL WHERE id=%s",
            (ext["page_count"], len(rows), ext["total_chars"], config.EMBED_MODEL_NAME, doc_id))
        retrieval.invalidate()

        total = time.time() - t_all
        return {"ok": True, "chunks": len(rows), "pages": ext["page_count"],
                "chars": ext["total_chars"], "parse_s": round(parse_s, 2),
                "embed_s": round(embed_s, 2), "total_s": round(total, 2),
                "embed_per_s": round(len(rows) / max(embed_s, 1e-6), 2)}
    except Exception as e:
        msg = f"{type(e).__name__}: {e}"[:500]
        db.execute("UPDATE documents SET status='failed', error_message=%s WHERE id=%s",
                   (msg, doc_id))
        retrieval.invalidate()
        return {"ok": False, "error": msg}


def delete_document(doc_id):
    doc = db.query("SELECT * FROM documents WHERE id=%s", (doc_id,), one=True)
    if not doc:
        return False
    db.execute("DELETE FROM documents WHERE id=%s", (doc_id,))   # 级联删 chunks/pages/会话/卡片
    p = Path(doc["storage_path"])
    if p.exists():
        try:
            shutil.rmtree(p.parent, ignore_errors=True)
        except OSError:
            pass
    retrieval.invalidate()
    return True
