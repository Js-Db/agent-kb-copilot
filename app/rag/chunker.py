"""切块（chunking）：把长文档切成带重叠的小片段，是 RAG 检索质量的第一道关口。

三条原则（面试可以直接背）：
1. 按语义单元切：优先按 Markdown 标题切，一个「## 小节」就是一个完整语义块，
   比按固定字数硬切精准得多；
2. 超长再降级：某个小节过长时，才退回按段落 + 重叠切；
3. 保留标题上下文：每个片段都带上所属标题，避免"这段在讲什么"的信息丢失。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from .loader import Document

DEFAULT_CHUNK_SIZE = 320   # 中文字符数，约 200~250 token
DEFAULT_OVERLAP = 64       # 约 1/5 重叠
MIN_SECTION_CHARS = 30     # 过短的小节并入下一节，避免碎片

_HEADING = re.compile(r"^(#{1,6})\s+(.*)$")


@dataclass
class Chunk:
    chunk_id: str
    doc_id: str
    title: str
    text: str
    order: int
    meta: dict

    def to_dict(self) -> dict:
        return {
            "chunk_id": self.chunk_id,
            "doc_id": self.doc_id,
            "title": self.title,
            "text": self.text,
            "order": self.order,
            "meta": self.meta,
        }

    @classmethod
    def from_dict(cls, d: dict) -> "Chunk":
        return cls(**d)


def split_text(text: str, size: int = DEFAULT_CHUNK_SIZE, overlap: int = DEFAULT_OVERLAP) -> list[str]:
    """按段落切分，段落超长再硬切，相邻片段加重叠。这是小节内部分段时的降级方案。"""
    if size <= 0:
        raise ValueError("size 必须为正数")
    overlap = max(0, min(overlap, size // 2))

    paragraphs = [p.strip() for p in text.replace("\r\n", "\n").split("\n\n") if p.strip()]
    pieces: list[str] = []
    for p in paragraphs:
        if len(p) <= size:
            pieces.append(p)
        else:
            start = 0
            while start < len(p):
                pieces.append(p[start : start + size])
                start += size - overlap

    # 相邻短块合并，避免碎片化
    merged: list[str] = []
    buf = ""
    for p in pieces:
        if not buf:
            buf = p
        elif len(buf) + len(p) + 2 <= size:
            buf = f"{buf}\n\n{p}"
        else:
            merged.append(buf)
            buf = p
    if buf:
        merged.append(buf)

    # 加滑动重叠，保证跨片段语义连续
    if overlap and len(merged) > 1:
        out = [merged[0]]
        for prev, cur in zip(merged, merged[1:]):
            out.append(f"{prev[-overlap:]}\n{cur}")
        return out
    return merged


def split_sections(text: str) -> list[tuple[str, str]]:
    """按 Markdown 标题切出 (小节标题, 小节正文)。一级标题视为文档标题，直接丢弃。"""
    sections: list[tuple[str, list[str]]] = [("", [])]
    for line in text.replace("\r\n", "\n").split("\n"):
        m = _HEADING.match(line.strip())
        if m:
            if len(m.group(1)) == 1:          # H1 是文档标题，已在 Document.title 里
                continue
            sections.append((m.group(2).strip(), []))
        else:
            sections[-1][1].append(line)

    out: list[tuple[str, str]] = []
    buffer: list[str] = []
    buffer_title = ""
    for title, lines in sections:
        body = "\n".join(lines).strip()
        if not body:
            continue
        if len(body) < MIN_SECTION_CHARS:     # 太短的小节攒起来并入下一节
            buffer.append(f"{title}\n{body}" if title else body)
            buffer_title = buffer_title or title
            continue
        if buffer:
            body = "\n".join(buffer + [f"{title}\n{body}" if title else body])
            buffer, title = [], buffer_title
        out.append((title, body))
    if buffer:
        out.append((buffer_title, "\n".join(buffer)))
    return out


def chunk_documents(
    docs: list[Document],
    size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_OVERLAP,
) -> list[Chunk]:
    chunks: list[Chunk] = []
    for doc in docs:
        order = 0
        for section_title, body in split_sections(doc.text):
            pieces = split_text(body, size=size, overlap=overlap) if len(body) > size else [body]
            for piece in pieces:
                title = f"{doc.title} / {section_title}" if section_title else doc.title
                chunks.append(
                    Chunk(
                        chunk_id=f"{doc.doc_id}#{order}",
                        doc_id=doc.doc_id,
                        title=title,
                        text=f"{section_title}\n{piece}" if section_title and not piece.startswith(section_title) else piece,
                        order=order,
                        meta={"path": doc.path, "section": section_title},
                    )
                )
                order += 1
    return chunks
