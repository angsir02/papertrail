# -*- coding: utf-8 -*-
"""PaperTrail 后端：登录、文档库、单篇问答（SSE 流式）、知识卡片、评估面板。"""
import json
import os
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fastapi import FastAPI, UploadFile, File, Form, HTTPException, Request, BackgroundTasks, Depends
from fastapi.responses import StreamingResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import auth
import config
import db
import embedding
import ingest
import llm
import rag
import reranker
import retrieval
import zotero

app = FastAPI(title="PaperTrail", version="1.0")

WEB_DIR = config.ROOT / "web"
_process_locks = {}
_locks_guard = threading.Lock()


# ---------------- 工具 ----------------
def _token_from(request: Request):
    tok = request.cookies.get("pt_token")
    if not tok:
        h = request.headers.get("Authorization", "")
        if h.lower().startswith("bearer "):
            tok = h[7:].strip()
    return tok


def current_user(request: Request):
    row = auth.user_by_token(_token_from(request))
    if not row:
        raise HTTPException(status_code=401, detail="未登录或登录已过期")
    return row


def _owned_doc(doc_id, user_id):
    doc = db.query("SELECT * FROM documents WHERE id=%s AND user_id=%s", (doc_id, user_id), one=True)
    if not doc:
        raise HTTPException(status_code=404, detail="文档不存在或无权访问")
    return doc


def _doc_lock(doc_id):
    with _locks_guard:
        lock = _process_locks.get(doc_id)
        if lock is None:
            lock = threading.Lock()
            _process_locks[doc_id] = lock
        return lock


def _process_bg(doc_id):
    lock = _doc_lock(doc_id)
    if not lock.acquire(blocking=False):
        return
    try:
        ingest.process(doc_id, force=True, verbose=False)
    finally:
        lock.release()


def _sse(event, data):
    return f"event: {event}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


# ---------------- 启动 ----------------
def _warm_models():
    """后台预热：bge-m3 每次查询都要用，先加载好；reranker 只在精排时用，
    也一并预热，免得第一次提问卡 30 秒。放在子线程里，不挡端口监听。"""
    try:
        t0 = time.time()
        embedding.load()
        print(f"[warm] bge-m3 就绪 {time.time()-t0:.1f}s 显存 {embedding.gpu_mem_gb()}GB")
        if config.RERANK_ENABLED:
            t0 = time.time()
            ok = reranker.available()
            print(f"[warm] reranker {'就绪' if ok else '不可用'} "
                  f"{time.time()-t0:.1f}s 显存 {embedding.gpu_mem_gb()}GB")
    except Exception as e:
        print(f"[warm] 预热失败（提问时会重试）: {type(e).__name__}: {e}")


@app.on_event("startup")
def _startup():
    db.init_db()
    auth.ensure_bootstrap_user()
    try:
        retrieval.build()
        print(f"[startup] 索引 {retrieval.stats()}")
    except Exception as e:
        print(f"[startup] 索引构建失败（可稍后重建）: {e}")
    threading.Thread(target=_warm_models, daemon=True).start()


# ---------------- 认证 ----------------
class LoginIn(BaseModel):
    username: str
    password: str


@app.post("/api/login")
def login(body: LoginIn):
    res = auth.login(body.username, body.password)
    if not res:
        raise HTTPException(status_code=401, detail="用户名或密码不对")
    resp = JSONResponse({"ok": True, "username": res["username"]})
    resp.set_cookie("pt_token", res["token"], httponly=True, samesite="lax",
                    max_age=config.SESSION_DAYS * 86400)
    return resp


@app.post("/api/logout")
def logout(request: Request):
    auth.logout(_token_from(request))
    resp = JSONResponse({"ok": True})
    resp.delete_cookie("pt_token")
    return resp


@app.get("/api/me")
def me(user=Depends(current_user)):
    return {"username": user["username"], "user_id": user["id"]}


# ---------------- 系统状态 ----------------
@app.get("/api/health")
def health():
    doc_stats = db.query("SELECT status, COUNT(*) c FROM documents GROUP BY status")
    return {
        "llm": config.LLM["model"],
        "db": config.DB["database"],
        "documents": {r["status"]: r["c"] for r in doc_stats},
        "index": retrieval.stats(),
        "reranker": {"enabled": config.RERANK_ENABLED, **reranker.state()},
        "config": {
            "top_k": config.TOP_K, "candidate_k": config.CANDIDATE_K,
            "rerank_top_n": config.RERANK_TOP_N,
            "chunk_tokens": config.CHUNK_TOKENS, "overlap": config.CHUNK_OVERLAP,
            "abstain_score": config.ABSTAIN_SCORE,
            "embedding_model": config.EMBED_MODEL_NAME,
        },
    }


@app.get("/api/health/llm")
def health_llm():
    return llm.health()


# ---------------- 文档 ----------------
@app.get("/api/documents")
def list_documents(user=Depends(current_user)):
    rows = db.query(
        "SELECT id,title,authors,pub_year,venue,doi,status,page_count,chunk_count,"
        "text_chars,error_message,created_at FROM documents "
        "WHERE user_id=%s ORDER BY created_at DESC", (user["id"],))
    for r in rows:
        r["created_at"] = str(r["created_at"])
    return rows


@app.get("/api/documents/{doc_id}")
def get_document(doc_id: str, user=Depends(current_user)):
    doc = _owned_doc(doc_id, user["id"])
    doc["created_at"] = str(doc["created_at"])
    doc["updated_at"] = str(doc["updated_at"])
    pages = db.query(
        "SELECT page_number, char_count FROM pages WHERE document_id=%s ORDER BY page_number",
        (doc_id,))
    doc["pages"] = pages
    return doc


@app.get("/api/documents/{doc_id}/pages/{page_no}")
def get_page(doc_id: str, page_no: int, user=Depends(current_user)):
    _owned_doc(doc_id, user["id"])
    row = db.query("SELECT page_number, content FROM pages WHERE document_id=%s AND page_number=%s",
                   (doc_id, page_no), one=True)
    if not row:
        raise HTTPException(status_code=404, detail="该页不存在")
    return row


@app.get("/api/documents/{doc_id}/pdf")
def get_pdf(doc_id: str, request: Request):
    """私有 PDF：必须带有效会话才能拿到文件，不暴露公开静态路径。"""
    user = auth.user_by_token(_token_from(request))
    if not user:
        raise HTTPException(status_code=401, detail="未登录")
    doc = _owned_doc(doc_id, user["id"])
    p = Path(doc["storage_path"])
    if not p.exists():
        raise HTTPException(status_code=404, detail="文件已丢失")
    return FileResponse(str(p), media_type="application/pdf",
                        filename=f"{doc['title'][:60]}.pdf")


@app.post("/api/documents/upload")
async def upload(background: BackgroundTasks, user=Depends(current_user),
                 file: UploadFile = File(...), title: str = Form(""),
                 authors: str = Form(""), pub_year: str = Form("")):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="只支持 PDF")
    raw = await file.read()
    mb = len(raw) / 2 ** 20
    if mb > config.MAX_PDF_MB:
        raise HTTPException(status_code=400, detail=f"文件超过 {config.MAX_PDF_MB} MB")
    if not raw[:5].startswith(b"%PDF"):
        raise HTTPException(status_code=400, detail="不是有效的 PDF 文件")

    tmp_dir = config.STORAGE_DIR / "_upload"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    tmp = tmp_dir / f"{int(time.time()*1000)}_{file.filename}"
    tmp.write_bytes(raw)
    try:
        doc_id, existed = ingest.register_document(
            user["id"], tmp, title=title or file.filename.rsplit(".", 1)[0],
            authors=authors or None, pub_year=int(pub_year) if pub_year.isdigit() else None)
    finally:
        try:
            tmp.unlink()
        except OSError:
            pass

    if not existed:
        background.add_task(_process_bg, doc_id)
    return {"ok": True, "document_id": doc_id, "duplicated": existed}


@app.post("/api/documents/{doc_id}/process")
def reprocess(doc_id: str, background: BackgroundTasks, user=Depends(current_user)):
    _owned_doc(doc_id, user["id"])
    background.add_task(_process_bg, doc_id)
    return {"ok": True, "status": "processing"}


@app.delete("/api/documents/{doc_id}")
def delete_document(doc_id: str, user=Depends(current_user)):
    _owned_doc(doc_id, user["id"])
    ingest.delete_document(doc_id)
    return {"ok": True}


@app.post("/api/documents/import-zotero")
def import_zotero(user=Depends(current_user)):
    """一键把 Zotero 库里的 PDF 全部登记进来（后台逐篇处理）。"""
    try:
        items = zotero.list_items()
    except FileNotFoundError as e:
        raise HTTPException(status_code=400, detail=str(e))
    added = []
    for it in items:
        doc_id, existed = ingest.register_document(
            user["id"], it["pdf_path"], title=it["title"], authors=it["authors"],
            pub_year=it["year"], venue=it["venue"], doi=it["doi"])
        if not existed:
            added.append(doc_id)
    threading.Thread(target=_drain_queue, args=(added,), daemon=True).start()
    return {"ok": True, "found": len(items), "new": len(added),
            "note": "新文档已在后台开始解析，刷新列表可看进度"}


def _drain_queue(doc_ids):
    for d in doc_ids:
        _process_bg(d)


@app.post("/api/documents/{doc_id}/summary")
def summary(doc_id: str, user=Depends(current_user)):
    doc = _owned_doc(doc_id, user["id"])
    if doc["status"] != "ready":
        raise HTTPException(status_code=400, detail="文档尚未处理完成")
    res = rag.summarize_document(user["id"], doc_id)
    if not res.get("ok"):
        raise HTTPException(status_code=400, detail=res.get("error", "速读失败"))
    return res


@app.get("/api/index/rebuild")
def rebuild_index(user=Depends(current_user)):
    idx = retrieval.build()
    return {"ok": True, "chunks": idx.size()}


# ---------------- 会话与问答 ----------------
class ChatIn(BaseModel):
    question: str
    conversationId: str | None = None
    mode: str | None = None


@app.get("/api/documents/{doc_id}/conversations")
def list_conversations(doc_id: str, user=Depends(current_user)):
    _owned_doc(doc_id, user["id"])
    rows = db.query(
        "SELECT c.id, c.title, c.created_at, COUNT(m.id) AS msg_count "
        "FROM conversations c LEFT JOIN messages m ON m.conversation_id=c.id "
        "WHERE c.document_id=%s AND c.user_id=%s GROUP BY c.id ORDER BY c.created_at DESC",
        (doc_id, user["id"]))
    for r in rows:
        r["created_at"] = str(r["created_at"])
    return rows


@app.get("/api/conversations/{conv_id}/messages")
def get_messages(conv_id: str, user=Depends(current_user)):
    conv = db.query("SELECT * FROM conversations WHERE id=%s AND user_id=%s",
                    (conv_id, user["id"]), one=True)
    if not conv:
        raise HTTPException(status_code=404, detail="会话不存在")
    rows = db.query("SELECT * FROM messages WHERE conversation_id=%s ORDER BY created_at",
                    (conv_id,))
    for r in rows:
        r["created_at"] = str(r["created_at"])
    return {"conversation": {"id": conv["id"], "title": conv["title"]}, "messages": rows}


def _ensure_conversation(conv_id, doc_id, user_id, question):
    if conv_id:
        conv = db.query("SELECT * FROM conversations WHERE id=%s AND user_id=%s",
                        (conv_id, user_id), one=True)
        if conv:
            return conv["id"]
    new_id = db.new_id()
    title = question[:40] if question else "新对话"
    db.execute("INSERT INTO conversations (id,document_id,user_id,title) VALUES (%s,%s,%s,%s)",
               (new_id, doc_id, user_id, title))
    return new_id


def _history_of(conv_id, user_id):
    rows = db.query(
        "SELECT role, content FROM messages WHERE conversation_id=%s ORDER BY created_at DESC LIMIT 10",
        (conv_id,))
    return [{"role": r["role"], "content": r["content"]} for r in reversed(rows)]


@app.post("/api/documents/{doc_id}/chat")
def chat(doc_id: str, body: ChatIn, user=Depends(current_user)):
    doc = _owned_doc(doc_id, user["id"])
    if doc["status"] != "ready":
        raise HTTPException(status_code=400, detail="文档尚未处理完成，请稍后再问")
    q = (body.question or "").strip()
    if not q:
        raise HTTPException(status_code=400, detail="问题不能为空")

    conv_id = _ensure_conversation(body.conversationId, doc_id, user["id"], q)
    history = _history_of(conv_id, user["id"])

    def gen():
        uid = db.new_id()
        user_msg_id = db.new_id()
        db.execute("INSERT INTO messages (id,conversation_id,user_id,role,content) "
                   "VALUES (%s,%s,%s,'user',%s)", (user_msg_id, conv_id, user["id"], q))
        t0 = time.time()
        parts, final = [], {}
        try:
            for event, payload in rag.answer_stream(q, user["id"], [doc_id],
                                                   history=history, mode=body.mode):
                if event == "delta":
                    parts.append(payload)
                if event == "done":
                    final = payload
                yield _sse(event, payload)
            text = "".join(parts)
            final.setdefault("citations", [])
            db.execute(
                "INSERT INTO messages (id,conversation_id,user_id,role,content,citations_json,meta_json) "
                "VALUES (%s,%s,%s,'assistant',%s,%s,%s)",
                (uid, conv_id, user["id"], text,
                 json.dumps(final.get("citations", []), ensure_ascii=False),
                 json.dumps({"abstained": final.get("abstained"),
                             "uncited": final.get("uncited"),
                             "invalid": final.get("invalid_citations"),
                             "elapsed_s": round(time.time() - t0, 2),
                             "meta": final.get("meta", {})}, ensure_ascii=False)))
            yield _sse("saved", {"messageId": uid, "conversationId": conv_id,
                                 "elapsed_s": round(time.time() - t0, 2)})
        except Exception as e:  # 流中断也要让前端知道
            yield _sse("error", {"message": f"{type(e).__name__}: {e}"})

    return StreamingResponse(gen(), media_type="text/event-stream",
                             headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


class AskIn(BaseModel):
    question: str
    documentIds: list[str] | None = None
    mode: str | None = None
    topK: int | None = None


@app.post("/api/ask")
def ask(body: AskIn, user=Depends(current_user)):
    """跨文档检索问答（不落会话），给评估和调试用。"""
    res = rag.answer(body.question, user["id"], body.documentIds, mode=body.mode,
                     top_k=body.topK, want_debug=True)
    return res


@app.post("/api/search")
def search(body: AskIn, user=Depends(current_user)):
    """只检索不生成，方便看召回情况。"""
    mode = body.mode or "auto"
    t0 = time.time()
    res = retrieval.retrieve(body.question, user_id=user["id"],
                             document_ids=body.documentIds, mode=mode,
                             top_k=body.topK or 10)
    return {"items": [{k: v for k, v in it.items() if k != "content"} |
                      {"excerpt": it["content"][:220]} for it in res["items"]],
            "debug": res["debug"], "elapsed_s": round(time.time() - t0, 3)}


# ---------------- 知识卡片 ----------------
class CardIn(BaseModel):
    documentId: str
    question: str
    answer: str
    citations: list | None = None
    conversationId: str | None = None
    messageId: str | None = None
    note: str | None = None
    tags: str | None = None


@app.post("/api/cards")
def create_card(body: CardIn, user=Depends(current_user)):
    _owned_doc(body.documentId, user["id"])
    cid = db.new_id()
    db.execute(
        "INSERT INTO knowledge_cards (id,user_id,document_id,conversation_id,message_id,"
        "question,answer,citations_json,note,tags) VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)",
        (cid, user["id"], body.documentId, body.conversationId, body.messageId,
         body.question, body.answer,
         json.dumps(body.citations or [], ensure_ascii=False), body.note, body.tags))
    return {"ok": True, "id": cid}


@app.get("/api/cards")
def list_cards(user=Depends(current_user), doc: str = "", tag: str = ""):
    sql = ("SELECT k.id,k.question,k.answer,k.note,k.tags,k.created_at,k.document_id,"
           "d.title AS document_title FROM knowledge_cards k "
           "JOIN documents d ON d.id=k.document_id WHERE k.user_id=%s")
    params = [user["id"]]
    if doc:
        sql += " AND k.document_id=%s"
        params.append(doc)
    if tag:
        sql += " AND k.tags LIKE %s"
        params.append(f"%{tag}%")
    sql += " ORDER BY k.created_at DESC"
    rows = db.query(sql, tuple(params))
    for r in rows:
        r["created_at"] = str(r["created_at"])
    return rows


@app.delete("/api/cards/{card_id}")
def delete_card(card_id: str, user=Depends(current_user)):
    n = db.execute("DELETE FROM knowledge_cards WHERE id=%s AND user_id=%s", (card_id, user["id"]))
    if not n:
        raise HTTPException(status_code=404, detail="卡片不存在")
    return {"ok": True}


# ---------------- 静态页面 ----------------
app.mount("/static", StaticFiles(directory=str(WEB_DIR)), name="static")


@app.get("/")
def index():
    return FileResponse(str(WEB_DIR / "index.html"))
