# -*- coding: utf-8 -*-
"""页面感知分块：句子边界切分、目标长度 + 重叠、保留 page_start/page_end。

不分页合并（除非整页极短），因为引用必须能准确指到页。
"""
import re

import config

_SENT_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'\(\[\u4e00-\u9fff])|(?<=[\u3002\uff01\uff1f])")
_BOILER = re.compile(
    r"(references\s*$|et al\.\s*$|^\s*\[\d+\]\s|^\s*\d+\s*$)", re.I)


def est_tokens(s: str) -> int:
    """快速估算：英文 4.2 字符/token，中文 1.2 字符/token。"""
    if not s:
        return 0
    ascii_n = sum(1 for c in s if ord(c) < 128)
    other = len(s) - ascii_n
    return int(ascii_n / 4.2 + other / 1.2) + 1


def split_sentences(text: str):
    text = text.strip()
    if not text:
        return []
    parts = _SENT_END.split(text)
    out = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        # 超长无标点段落强制切开
        if len(p) > 1200:
            for i in range(0, len(p), 900):
                out.append(p[i:i + 900].strip())
        else:
            out.append(p)
    return out


def _alpha_ratio(s: str) -> float:
    if not s:
        return 0.0
    letters = sum(1 for c in s if c.isalpha() or "\u4e00" <= c <= "\u9fff")
    return letters / len(s)


def _is_junk(s: str) -> bool:
    t = s.strip()
    if est_tokens(t) < 20:
        return True
    if _alpha_ratio(t) < 0.35:
        return True
    if _BOILER.match(t) and est_tokens(t) < 30:
        return True
    return False


def chunk_pages(pages, target=None, overlap=None, min_tokens=25):
    """pages: [{page_number, content}] -> [{chunk_index,page_start,page_end,content,tokens}]"""
    target = target or config.CHUNK_TOKENS
    overlap = overlap or config.CHUNK_OVERLAP
    overlap = min(overlap, max(20, target // 3))

    chunks = []
    idx = 0
    for page in pages:
        pno = page["page_number"]
        paras = [p.strip() for p in page["content"].split("\n\n") if p.strip()]
        # (句子, 段落号)
        sents = []
        for pi, para in enumerate(paras):
            for st in split_sentences(para):
                sents.append((st, pi))
        if not sents:
            continue

        cur, cur_tok = [], 0
        cur_start_page = pno

        def flush(final=False):
            nonlocal idx, cur, cur_tok
            if not cur:
                return
            text = _render(cur)
            if not _is_junk(text):
                chunks.append({
                    "chunk_index": idx,
                    "page_start": cur_start_page,
                    "page_end": pno,
                    "content": text,
                    "tokens": est_tokens(text),
                })
                idx += 1
            if not final:
                tail = _take_tail(cur, overlap)
                cur = tail
                cur_tok = sum(est_tokens(s) for s, _ in tail)
            else:
                cur, cur_tok = [], 0

        for sent, pi in sents:
            st = est_tokens(sent)
            if cur and cur_tok + st > target * 1.15:
                flush()
            cur.append((sent, pi))
            cur_tok += st
            if cur_tok >= target:
                flush()
        flush(final=True)

    return chunks


def _render(pairs):
    """同段落句子用空格连，段落之间空行。"""
    if not pairs:
        return ""
    out = [pairs[0][0]]
    for i in range(1, len(pairs)):
        if pairs[i][1] == pairs[i - 1][1]:
            out.append(" " + pairs[i][0])
        else:
            out.append("\n\n" + pairs[i][0])
    return "".join(out).strip()


def _take_tail(pairs, tokens):
    """从尾部取若干句做重叠上下文。"""
    acc, taken = 0, []
    for sent, pi in reversed(pairs):
        t = est_tokens(sent)
        if acc + t > tokens and taken:
            break
        taken.append((sent, pi))
        acc += t
    taken.reverse()
    return taken
