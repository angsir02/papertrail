# -*- coding: utf-8 -*-
"""国家超算中心 GLM 客户端（OpenAI 兼容协议）。

注意：GLM-5.3-Flash 会返回 reasoning_content（思维链），绝不能混进最终回答，
这里只取 choices[0].message.content 的正文。
"""
import json
import time
import requests

import config

_SESSION = requests.Session()


class LLMError(RuntimeError):
    pass


def _headers():
    return {
        "Authorization": f"Bearer {config.LLM['api_key']}",
        "Content-Type": "application/json",
    }


def _url():
    return config.LLM["base_url"].rstrip("/") + "/chat/completions"


def _base_payload(messages, temperature, max_tokens, stream):
    payload = {
        "model": config.LLM["model"],
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "stream": stream,
    }
    if not config.LLM_THINKING:
        # GLM 的思维链会占用 max_tokens，实测默认设置下 content 会是空的
        payload["thinking"] = {"type": "disabled"}
    return payload


def chat(messages, temperature=0.2, max_tokens=1600, retries=2, timeout=None):
    payload = _base_payload(messages, temperature, max_tokens, False)
    timeout = timeout or config.LLM["timeout"]
    last = None
    for attempt in range(retries + 1):
        try:
            r = _SESSION.post(_url(), headers=_headers(), json=payload, timeout=timeout)
            if r.status_code == 200:
                data = r.json()
                msg = data["choices"][0]["message"]
                content = (msg.get("content") or "").strip()
                reasoning = msg.get("reasoning_content") or ""
                # 万一只拿到思维链没拿到正文，不算成功
                if not content:
                    last = f"模型只返回了思维链没有正文（reasoning {len(reasoning)} 字），请把 max_tokens 调大"
                    payload["max_tokens"] = max(payload["max_tokens"] * 2, 2400)
                    if attempt < retries:
                        continue
                    break
                return {"content": content, "reasoning": reasoning,
                        "usage": data.get("usage", {})}
            last = f"HTTP {r.status_code}: {r.text[:300]}"
            if r.status_code in (400, 401, 403):
                break
        except requests.RequestException as e:
            last = f"{type(e).__name__}: {e}"
        if attempt < retries:
            time.sleep(1.5 * (attempt + 1))
    raise LLMError(last or "unknown error")


def stream_chat(messages, temperature=0.2, max_tokens=1600, timeout=None):
    """逐块 yield 正文增量；思维链内容丢弃。"""
    payload = _base_payload(messages, temperature, max_tokens, True)
    timeout = timeout or config.LLM["timeout"]
    try:
        with _SESSION.post(_url(), headers=_headers(), json=payload,
                           timeout=timeout, stream=True) as r:
            if r.status_code != 200:
                raise LLMError(f"HTTP {r.status_code}: {r.text[:300]}")
            # 必须自己按 UTF-8 解码：requests 对 text/event-stream 默认按 ISO-8859-1 解，
            # 用 decode_unicode=True 会让中文变成 mojibake（UTF-8 字节被当 latin-1 再编码一次）
            for raw in r.iter_lines(decode_unicode=False):
                if not raw:
                    continue
                line = raw.decode("utf-8", "replace")
                if not line.startswith("data:"):
                    continue
                body = line[5:].strip()
                if body == "[DONE]":
                    break
                try:
                    obj = json.loads(body)
                except json.JSONDecodeError:
                    continue
                choices = obj.get("choices") or []
                if not choices:
                    continue
                delta = choices[0].get("delta") or {}
                piece = delta.get("content")
                if piece:
                    yield piece
    except requests.RequestException as e:
        raise LLMError(f"{type(e).__name__}: {e}")


def health():
    """探活。注意两点：
    1) max_tokens 不能给小——即使关了思维链，模型偶尔仍会吐几十到几百字 reasoning
       把预算吃光，让正文为空；
    2) 因此「正文为空」不等于接口不可用，只说明这一次被思维链占满了。
    """
    try:
        r = chat([{"role": "user", "content": "只回复 OK"}], max_tokens=200, retries=0, timeout=90)
        return {"ok": True, "reply": r["content"][:20], "usage": r.get("usage", {})}
    except LLMError as e:
        msg = str(e)
        if "只返回了思维链" in msg:
            return {"ok": True, "reply": "", "note": "接口可用，但本次正文被思维链占满了"}
        return {"ok": False, "error": msg}
