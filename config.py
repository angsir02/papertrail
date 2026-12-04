# -*- coding: utf-8 -*-
"""集中配置：读 .env，提供全局常量。不依赖 python-dotenv。"""
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent


def _load_env(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        # 环境变量优先，便于临时覆盖
        os.environ.setdefault(k, v)


_load_env(ROOT / ".env")

def _s(k, d=""):
    return os.environ.get(k, d)

def _i(k, d=0):
    try:
        return int(os.environ.get(k, d))
    except (TypeError, ValueError):
        return d

def _f(k, d=0.0):
    try:
        return float(os.environ.get(k, d))
    except (TypeError, ValueError):
        return d

def _b(k, d=True):
    v = os.environ.get(k)
    if v is None:
        return d
    return v.strip().lower() in ("1", "true", "yes", "on")


# 数据库
DB = dict(
    host=_s("MYSQL_HOST", "127.0.0.1"),
    port=_i("MYSQL_PORT", 3306),
    user=_s("MYSQL_USER", "root"),
    password=_s("MYSQL_PASSWORD", ""),
    database=_s("MYSQL_DATABASE", "papertrail"),
    charset="utf8mb4",
    autocommit=False,
)

# 登录
APP_USERNAME = _s("APP_USERNAME", "angsir")
APP_PASSWORD = _s("APP_PASSWORD", "papertrail")
SESSION_DAYS = _i("SESSION_DAYS", 30)

# LLM
LLM = dict(
    base_url=_s("LLM_BASE_URL", "https://api.scnet.cn/api/llm/v1"),
    api_key=_s("LLM_API_KEY", ""),
    model=_s("LLM_MODEL", "GLM-5.3-Flash"),
    timeout=_i("LLM_TIMEOUT", 180),
)
# 是否让模型输出思维链。关闭更快、也不会出现「思考把 token 用光导致空回答」
LLM_THINKING = _b("LLM_THINKING", False)

# 模型
EMBED_MODEL_PATH = _s("EMBED_MODEL_PATH", "")
RERANK_MODEL_PATH = _s("RERANK_MODEL_PATH", "")
EMBED_DEVICE = _s("EMBED_DEVICE", "cuda")
RERANK_DEVICE = _s("RERANK_DEVICE", "cuda")
RERANK_ENABLED = _b("RERANK_ENABLED", True)
EMBED_DIM = 1024
EMBED_MODEL_NAME = "BAAI/bge-m3"

# Zotero 库目录（留空则「导入 Zotero」不可用，但不影响上传 PDF）
ZOTERO_DIR = _s("ZOTERO_DIR", "")

# 入库
CHUNK_TOKENS = _i("CHUNK_TOKENS", 420)
CHUNK_OVERLAP = _i("CHUNK_OVERLAP", 80)
MAX_PAGE_CHARS = _i("MAX_PAGE_CHARS", 20000)
MAX_PDF_MB = 30
MAX_PDF_PAGES = 120

# 检索
TOP_K = _i("TOP_K", 6)
CANDIDATE_K = _i("CANDIDATE_K", 24)
RERANK_TOP_N = _i("RERANK_TOP_N", 12)
RRF_K = _i("RRF_K", 60)
ABSTAIN_SCORE = _f("ABSTAIN_SCORE", 0.02)
# 稀疏检索是否按语料补 IDF（BGE-M3 原始词权重不含 IDF）
SPARSE_IDF = _b("SPARSE_IDF", True)
# RRF 融合时两路的权重
DENSE_WEIGHT = _f("DENSE_WEIGHT", 1.0)
SPARSE_WEIGHT = _f("SPARSE_WEIGHT", 1.0)

STORAGE_DIR = ROOT / "storage"
STORAGE_DIR.mkdir(exist_ok=True)
