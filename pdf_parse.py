# -*- coding: utf-8 -*-
"""PDF 按页抽取文本 + 双栏重排 + 页眉页脚去除 + 断字号修复。

关键点：学术论文多为双栏，PyMuPDF 默认按几何位置输出会把左右栏交错，
所以这里做「按栏分带」重排：全宽块（标题/图表）单独成带，带内先左栏后右栏。
"""
import re
from collections import Counter

import fitz  # PyMuPDF

# 有些 PDF（尤其会议排版稿）会刷出成百上千条 MuPDF 警告，对结果无影响，直接静音
try:
    fitz.TOOLS.mupdf_display_errors(False)
    fitz.TOOLS.mupdf_display_warnings(False)
except Exception:
    pass

LIGATURES = {
    "\ufb00": "ff", "\ufb01": "fi", "\ufb02": "fl", "\ufb03": "ffi",
    "\ufb04": "ffl", "\ufb05": "st", "\ufb06": "st",
    "\u00ad": "", "\u200b": "", "\u200c": "", "\u200d": "", "\ufeff": "",
    "\u00a0": " ", "\u2009": " ", "\u200a": " ", "\u202f": " ",
}

PAGE_NO_RE = re.compile(r"^\s*(page\s*)?[-–—]?\s*\d{1,4}\s*[-–—]?\s*$", re.I)
ARXIV_RE = re.compile(r"^\s*arxiv:\d{4}\.\d{4,5}", re.I)


def _clean(s: str) -> str:
    for k, v in LIGATURES.items():
        s = s.replace(k, v)
    s = s.replace("\r\n", "\n").replace("\r", "\n")
    # 行末断字：exam-\nple -> example（要求连字符前是字母）
    s = re.sub(r"([A-Za-z])-\n([a-z])", r"\1\2", s)
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    s = re.sub(r"[ \t]{2,}", " ", s)
    return s.strip()


def _norm_key(line: str) -> str:
    """页眉页脚指纹：去掉数字、压缩空白、小写。"""
    s = re.sub(r"\d+", "#", line.strip().lower())
    s = re.sub(r"\s+", " ", s)
    return s


def _is_full_width(block, mid, text_w):
    x0, _, x1, _, txt = block[0], block[1], block[2], block[3], block[4]
    if (x1 - x0) > 0.72 * text_w:
        return True
    return x0 < mid - 12 and x1 > mid + 12


def _order_blocks(blocks, page_w):
    """按栏分带重排，返回阅读顺序的文本块列表。"""
    if not blocks:
        return []
    xs0 = min(b[0] for b in blocks)
    xs1 = max(b[2] for b in blocks)
    text_w = max(xs1 - xs0, 1.0)
    mid = (xs0 + xs1) / 2.0

    n_left = sum(1 for b in blocks if b[2] <= mid + 8)
    n_right = sum(1 for b in blocks if b[0] >= mid - 8)
    two_col = n_left >= 3 and n_right >= 3

    items = sorted(blocks, key=lambda b: (b[1], b[0]))
    if not two_col:
        return [b[4].strip() for b in items if b[4].strip()]

    fulls = [b for b in items if _is_full_width(b, mid, text_w)]
    has_full = len(fulls) > 0

    seq = []
    if not has_full:
        left = sorted([b for b in items if b[0] < mid], key=lambda b: b[1])
        right = sorted([b for b in items if b[0] >= mid], key=lambda b: b[1])
        seq = left + right
    else:
        i = 0
        while i < len(items):
            b = items[i]
            if _is_full_width(b, mid, text_w):
                seq.append(b)
                i += 1
                continue
            band = []
            while i < len(items) and not _is_full_width(items[i], mid, text_w):
                band.append(items[i])
                i += 1
            band.sort(key=lambda x: (0 if x[0] < mid else 1, x[1]))
            seq.extend(band)
    return [b[4].strip() for b in seq if b[4].strip()]


def _edge_lines(doc):
    """收集每页首尾行，用于识别重复页眉页脚。"""
    edges = []
    for page in doc:
        blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
        if not blocks:
            edges.append([])
            continue
        blocks.sort(key=lambda b: (b[1], b[0]))
        first = blocks[0][4].strip().splitlines()
        last = blocks[-1][4].strip().splitlines()
        cand = []
        if first:
            cand.append(first[0])
        if last:
            cand.append(last[-1])
        edges.append(cand)
    return edges


def extract(path, max_pages=None):
    """返回 dict(page_count, pages=[{page_number, content, chars}], empty_pages)"""
    doc = fitz.open(path)
    try:
        n = doc.page_count
        edges = _edge_lines(doc)
        cnt = Counter()
        for cand in edges:
            for ln in cand:
                k = _norm_key(ln)
                if 3 <= len(k) <= 120:
                    cnt[k] += 1
        # 出现在 40% 以上页面（且至少 3 页）的行视为版式噪声
        threshold = max(3, int(0.4 * n))
        boiler = {k for k, c in cnt.items() if c >= threshold and n >= 4}

        pages, empty = [], 0
        limit = min(n, max_pages) if max_pages else n
        for idx in range(limit):
            page = doc[idx]
            blocks = [b for b in page.get_text("blocks") if b[6] == 0 and b[4].strip()]
            ordered = _order_blocks(blocks, page.rect.width)
            keep = []
            for t in ordered:
                lines = [ln for ln in t.splitlines() if ln.strip()]
                lines = [ln for ln in lines if not PAGE_NO_RE.match(ln) and not ARXIV_RE.match(ln)]
                if n >= 4:
                    lines = [ln for ln in lines if _norm_key(ln) not in boiler]
                if lines:
                    keep.append("\n".join(lines))
            text = _clean("\n\n".join(keep))
            if len(text) < 40:
                empty += 1
            pages.append({"page_number": idx + 1, "content": text, "chars": len(text)})
        total_chars = sum(p["chars"] for p in pages)
        return {
            "page_count": limit,
            "pages": pages,
            "empty_pages": empty,
            "total_chars": total_chars,
        }
    finally:
        doc.close()


def looks_scanned(extracted, page_count=None):
    """文本层是否可提取：平均每页字符太少就判为扫描件。"""
    pc = page_count or extracted.get("page_count") or 1
    return extracted.get("total_chars", 0) / max(pc, 1) < 120
