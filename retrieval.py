# -*- coding: utf-8 -*-
"""检索层：稠密(BLOB numpy 精确) + 稀疏(倒排) + RRF 融合 + 可选精排。

个人规模（几十篇论文、上千 chunk）下，把向量装进内存做精确检索比维护向量库更简单也更快，
这一点会在 docs/实测报告.md 里给出实测数字。
"""
import math
import threading
import numpy as np

import config
import db
import embedding
import reranker

_lock = threading.RLock()
_index = None


class Index:
    def __init__(self):
        self.version = 0
        self.ids = []            # chunk_id
        self.doc_ids = []        # document_id
        self.page_start = []
        self.page_end = []
        self.contents = []
        self.dense = np.zeros((0, config.EMBED_DIM), dtype=np.float32)
        self.sparse = []         # list[dict[int,float]]
        self.inverted = {}       # token_id -> [(row, weight)]
        self.df = {}             # token_id -> 文档频次（算 IDF 用）
        self.doc_meta = {}       # document_id -> {title, status}
        self.user_of_doc = {}    # document_id -> user_id
        self.doc_cjk = {}        # document_id -> [中文字符数, 总字符数]（判语言用）

    def add_many(self, rows):
        if not rows:
            return
        base = len(self.ids)
        dense_list, sparse_list = [], []
        for i, r in enumerate(rows):
            row = base + i
            self.ids.append(r["id"])
            self.doc_ids.append(r["document_id"])
            self.page_start.append(int(r["page_start"]))
            self.page_end.append(int(r["page_end"]))
            self.contents.append(r["content"])
            v = embedding.blob_to_dense(r["dense"])
            dense_list.append(v)
            sp = embedding.sparse_from_json(r["sparse"] if isinstance(r["sparse"], str) else "{}")
            sd = {int(k): float(v2) for k, v2 in sp.items()}
            sparse_list.append(sd)
            for tid, w in sd.items():
                self.inverted.setdefault(tid, []).append((row, w))
                self.df[tid] = self.df.get(tid, 0) + 1
            # 统计该文档的中文字符占比，供「同语言才走混合检索」判断
            txt = r["content"]
            cjk = sum(1 for ch in txt if "\u4e00" <= ch <= "\u9fff")
            acc = self.doc_cjk.setdefault(r["document_id"], [0, 0])
            acc[0] += cjk
            acc[1] += len(txt)
        self.dense = np.vstack([self.dense, np.asarray(dense_list, dtype=np.float32)]) \
            if len(self.dense) else np.asarray(dense_list, dtype=np.float32)
        self.sparse.extend(sparse_list)

    def size(self):
        return len(self.ids)


def build(user_id=None):
    """从 MySQL 全量装载索引（含已 ready 的文档）。"""
    global _index
    with _lock:
        idx = Index()
        docs = db.query(
            "SELECT id, user_id, title, status FROM documents WHERE status='ready'")
        for d in docs:
            idx.doc_meta[d["id"]] = {"title": d["title"], "status": d["status"]}
            idx.user_of_doc[d["id"]] = d["user_id"]
        doc_ids = list(idx.doc_meta.keys())
        if doc_ids:
            inlist = ",".join(["%s"] * len(doc_ids))
            rows = db.query(
                f"SELECT id, document_id, page_start, page_end, content, dense, sparse "
                f"FROM chunks WHERE document_id IN ({inlist}) "
                f"ORDER BY document_id, chunk_index", doc_ids)
            idx.add_many(rows)
        idx.version += 1
        _index = idx
        return idx


def get_index():
    global _index
    with _lock:
        if _index is None:
            build()
        return _index


def invalidate():
    global _index
    with _lock:
        _index = None


def _allowed_mask(idx, user_id=None, document_ids=None):
    n = idx.size()
    if n == 0:
        return np.zeros(0, dtype=bool)
    allow = np.ones(n, dtype=bool)
    if document_ids:
        s = set(document_ids)
        allow &= np.array([d in s for d in idx.doc_ids], dtype=bool)
    if user_id:
        s = {d for d, u in idx.user_of_doc.items() if u == user_id}
        allow &= np.array([d in s for d in idx.doc_ids], dtype=bool)
    return allow


def search_dense(qvec, k=30, user_id=None, document_ids=None):
    idx = get_index()
    if idx.size() == 0:
        return []
    allow = _allowed_mask(idx, user_id, document_ids)
    sims = idx.dense @ qvec.astype(np.float32)
    sims = np.where(allow, sims, -np.inf)
    k = min(k, int(allow.sum()))
    if k <= 0:
        return []
    order = np.argpartition(-sims, k - 1)[:k]
    order = order[np.argsort(-sims[order])]
    return [(int(i), float(sims[i]), "dense") for i in order if np.isfinite(sims[i])]


def search_sparse(qdict, k=30, user_id=None, document_ids=None, use_idf=None):
    """稀疏检索。BGE-M3 的词权重不带 IDF，直接相加会让高频词压过专业术语，
    所以这里按语料文档频次补一个 IDF（BM25 的核心那一项）。"""
    idx = get_index()
    if idx.size() == 0 or not qdict:
        return []
    use_idf = config.SPARSE_IDF if use_idf is None else use_idf
    allow = _allowed_mask(idx, user_id, document_ids)
    scores = np.zeros(idx.size(), dtype=np.float32)
    qmax = max(qdict.values()) or 1.0
    n = idx.size()
    for tid, qw in qdict.items():
        post = idx.inverted.get(int(tid))
        if not post:
            continue
        idf = math.log((n + 1) / (idx.df.get(int(tid), 1) + 0.5)) if use_idf else 1.0
        wq = (qw / qmax) * idf
        for row, dw in post:
            scores[row] += wq * dw
    scores = np.where(allow, scores, -np.inf)
    k = min(k, int(allow.sum()))
    if k <= 0:
        return []
    nz = np.nonzero(np.isfinite(scores) & (scores > 0))[0]
    if nz.size == 0:
        return []
    kk = min(k, nz.size)
    order = nz[np.argpartition(-scores[nz], kk - 1)[:kk]]
    order = order[np.argsort(-scores[order])]
    return [(int(i), float(scores[i]), "sparse") for i in order]


def rrf_fuse(rankings, k=60, weights=None):
    """rankings: list[list[(row, score, src)]] -> list[(row, fused)]"""
    acc = {}
    for ri, ranking in enumerate(rankings):
        w = (weights[ri] if weights else 1.0)
        for rank, item in enumerate(ranking):
            row = item[0]
            acc[row] = acc.get(row, 0.0) + w / (k + rank + 1)
    return sorted(acc.items(), key=lambda kv: -kv[1])


def _cjk_ratio(text):
    if not text:
        return 0.0
    return sum(1 for ch in text if "\u4e00" <= ch <= "\u9fff") / len(text)


def doc_is_cjk(idx, doc_id):
    cjk, total = idx.doc_cjk.get(doc_id, [0, 0])
    return total > 0 and cjk / total > 0.15


def auto_mode(query, document_ids=None):
    """按「查询语言 vs 文档语言」自动选检索方式。

    实测（见 docs/实测报告.md）：同语言时混合检索更强，中英跨语言时稀疏那一路
    因为字面不重合几乎失效，反而把密集检索的好结果挤下去。所以跨语言时只走向量。
    """
    idx = get_index()
    if idx.size() == 0:
        return "dense"
    q_cjk = _cjk_ratio(query) > 0.10
    if document_ids:
        flags = [doc_is_cjk(idx, d) for d in document_ids if d in idx.doc_cjk]
    else:
        flags = [c / t > 0.15 for c, t in idx.doc_cjk.values() if t]
    if not flags:
        return "dense"
    return "hybrid" if any(f == q_cjk for f in flags) else "dense"


def retrieve(query, user_id=None, document_ids=None,
             mode="auto", top_k=None, candidate_k=None,
             return_debug=False):
    """mode: auto | dense | sparse | hybrid | dense_rerank | hybrid_rerank"""
    idx = get_index()
    top_k = top_k or config.TOP_K
    candidate_k = candidate_k or config.CANDIDATE_K
    if mode == "auto":
        base = auto_mode(query, document_ids)
        do_rerank = config.RERANK_ENABLED
    else:
        do_rerank = mode.endswith("_rerank")
        base = mode[:-7] if do_rerank else mode
    resolved = f"{base}_rerank" if do_rerank else base

    if idx.size() == 0:
        return {"items": [], "debug": {"empty_index": True}}

    qvec, qsparse = embedding.encode_query(query)
    rankings = []
    if base == "dense":
        rankings.append(search_dense(qvec, candidate_k, user_id, document_ids))
        fused = [(r[0], r[1]) for r in rankings[0]]
    elif base == "sparse":
        rankings.append(search_sparse(qsparse, candidate_k, user_id, document_ids))
        fused = [(r[0], r[1]) for r in rankings[0]]
    else:
        d = search_dense(qvec, candidate_k, user_id, document_ids)
        s = search_sparse(qsparse, candidate_k, user_id, document_ids)
        rankings = [d, s]
        fused = rrf_fuse(rankings, k=config.RRF_K,
                         weights=[config.DENSE_WEIGHT, config.SPARSE_WEIGHT])

    if not fused:
        return {"items": [], "debug": {"no_candidates": True}}

    pool = fused[:max(candidate_k, top_k)]
    rows = [r for r, _ in pool]
    contents = [idx.contents[r] for r in rows]

    scored = []
    if do_rerank and config.RERANK_ENABLED and reranker.available():
        # 只精排前 N 条：本机 1650Ti 上重排约 360ms/条且无批量增益
        n = min(config.RERANK_TOP_N, len(rows))
        rs = reranker.score(query, contents[:n])
        scored = [(rows[i], float(rs[i]), float(pool[i][1])) for i in range(n)]
        scored.sort(key=lambda x: -x[1])
    else:
        scored = [(r, float(f), float(f)) for r, f in pool]

    items = []
    for row, score, fused_s in scored[:top_k]:
        items.append({
            "chunk_id": idx.ids[row],
            "document_id": idx.doc_ids[row],
            "document_title": idx.doc_meta.get(idx.doc_ids[row], {}).get("title", ""),
            "page_start": idx.page_start[row],
            "page_end": idx.page_end[row],
            "content": idx.contents[row],
            "score": score,
            "fused_score": fused_s,
        })
    return {"items": items,
            "debug": {"mode": resolved, "base": base, "rerank": do_rerank,
                      "candidates": len(pool), "index_size": idx.size()}}


def stats():
    idx = get_index()
    return {
        "chunks": idx.size(),
        "documents": len(idx.doc_meta),
        "dense_matrix_mb": round(idx.dense.nbytes / 2 ** 20, 2) if idx.size() else 0,
        "sparse_pairs": sum(len(s) for s in idx.sparse),
        "vocab_terms": len(idx.inverted),
        "reranker_loaded": reranker.is_loaded(),
        "gpu_mem_gb": embedding.gpu_mem_gb(),
    }
