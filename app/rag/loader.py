"""知识库文档加载：只读 markdown / txt，一个文件 = 一篇文档。"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Document:
    doc_id: str
    title: str
    text: str
    path: str = ""
    meta: dict = field(default_factory=dict)


SUPPORTED_SUFFIX = {".md", ".txt", ".markdown"}


def _guess_title(path: Path, text: str) -> str:
    """优先取第一个一级标题，没有就用文件名。"""
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("# "):
            return s[2:].strip()
    return path.stem


def load_documents(kb_dir: str | Path) -> list[Document]:
    root = Path(kb_dir)
    if not root.exists():
        return []
    docs: list[Document] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SUFFIX:
            continue
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            continue
        doc_id = path.relative_to(root).as_posix()
        docs.append(
            Document(
                doc_id=doc_id,
                title=_guess_title(path, text),
                text=text,
                path=str(path),
            )
        )
    return docs
