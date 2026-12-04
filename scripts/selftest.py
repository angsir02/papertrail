# -*- coding: utf-8 -*-
"""端到端自检：登录 -> 选文档 -> 流式问答 -> 会话落库 -> 存卡片 -> 引用页码。

服务需先启动：python run.py
"""
import json
import sys

import requests

BASE = "http://127.0.0.1:8010"


def main():
    s = requests.Session()
    r = s.post(f"{BASE}/api/login", json={"username": "angsir", "password": "papertrail"}, timeout=20)
    print("登录", r.status_code, r.json())
    assert r.status_code == 200

    docs = s.get(f"{BASE}/api/documents", timeout=20).json()
    doc = next(d for d in docs if "Attention Is All You Need" in d["title"])
    print(f"文档《{doc['title']}》 {doc['page_count']}页 {doc['chunk_count']}块")
    doc_id = doc["id"]

    q = "为什么注意力分数要除以根号dk？"
    print(f"\n提问：{q}")
    r = s.post(f"{BASE}/api/documents/{doc_id}/chat", json={"question": q},
               stream=True, timeout=180)
    print("SSE", r.status_code, r.headers.get("content-type"))
    events, answer, cites, done = [], "", [], {}
    for raw in r.iter_lines(decode_unicode=True):
        if not raw or not raw.startswith("data:"):
            continue
        body = raw[5:].strip()
        try:
            d = json.loads(body)
        except json.JSONDecodeError:
            continue
        events.append(d)
        if "stage" in d:
            print("  status:", d)
        elif isinstance(d, str):
            answer += d
        elif isinstance(d, list):
            cites = d
        elif "abstained" in d:
            done = d
    print(f"\n回答 {len(answer)} 字：")
    print(answer[:400].replace("\n", " "))
    print(f"\n引用 {len(cites)} 条：" + str([(c["id"], c["pageNumber"]) for c in cites]))
    print("done:", {k: v for k, v in done.items() if k != "citations"})

    convs = s.get(f"{BASE}/api/documents/{doc_id}/conversations", timeout=20).json()
    print(f"\n会话 {len(convs)} 个，最新：{convs[0]['title'][:30]}")
    msgs = s.get(f"{BASE}/api/conversations/{convs[0]['id']}/messages", timeout=20).json()
    for m in msgs["messages"]:
        cj = m["citations_json"]
        cj = json.loads(cj) if isinstance(cj, str) else cj
        print(f"  {m['role']:9s} {len(m['content']):4d} 字  引用 {len(cj or [])} 条")

    # 存卡片
    r = s.post(f"{BASE}/api/cards", json={
        "documentId": doc_id, "question": q, "answer": answer,
        "citations": cites, "conversationId": convs[0]["id"]}, timeout=20)
    print("\n存卡片", r.status_code, r.json())
    cards = s.get(f"{BASE}/api/cards", timeout=20).json()
    print(f"卡片数 {len(cards)}，首条：{cards[0]['question'][:30]}")

    # 拿一页原文
    pg = s.get(f"{BASE}/api/documents/{doc_id}/pages/4", timeout=20).json()
    print(f"\n第4页 {len(pg['content'])} 字符：{pg['content'][:100]}…")

    # 未登录必须 401
    r = requests.get(f"{BASE}/api/documents", timeout=10)
    print("\n未登录访问文档列表 ->", r.status_code, "(应为 401)")


if __name__ == "__main__":
    sys.exit(main())
