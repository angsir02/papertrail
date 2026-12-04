# -*- coding: utf-8 -*-
"""补测：/api/search、论文速读、LLM 连通性、索引统计。"""
import io
import json
import sys

import requests

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
BASE = "http://127.0.0.1:8010"

s = requests.Session()
s.post(f"{BASE}/api/login", json={"username": "angsir", "password": "papertrail"})

print("=== LLM 连通性 ===")
print(s.get(f"{BASE}/api/health/llm", timeout=120).json())

docs = s.get(f"{BASE}/api/documents", timeout=20).json()
lstm = next(d for d in docs if "LoRA" in d["title"])

print("\n=== 跨文档检索（不生成）===")
r = s.post(f"{BASE}/api/search", json={"question": "LoRA 怎么降低显存占用？", "mode": "auto"},
           timeout=120).json()
for it in r["items"][:4]:
    print(f"  {it['document_title'][:42]:44s} p{it['page_start']}  {it['score']}")
print("  debug:", r["debug"], f"{r['elapsed_s']}s")

print("\n=== 论文速读 ===")
r = s.post(f"{BASE}/api/documents/{lstm['id']}/summary", timeout=300).json()
if r.get("ok"):
    for k, v in r["summary"].items():
        print(f"  {k:12s} {str(v)[:110]}")
    print("  引用页:", [(c["id"], c["pageNumber"]) for c in r["citations"]])
else:
    print("  失败:", r)
