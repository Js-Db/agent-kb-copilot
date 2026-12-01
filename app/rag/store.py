"""向量库：负责"存向量 + 按相似度取回 top-k"。

抽象出 VectorStore 接口，实现两套：
- NumpyStore：纯 numpy 暴力检索。几千条片段内延迟 <5ms，够用且能讲清原理。
- ChromaStore：生产用，支持持久化与 HNSW 索引（可选依赖，未安装时给出明确提示）。
面试点：能说清"为什么小规模用暴力检索、什么量级才需要 ANN 索引"，比只会调库强。
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunker import Chunk


class VectorStore(Protocol):
    backend: str

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None: ...
    def search(self, query_vec: np.ndarray, top_k: int) -> list[tuple[Chunk, float]]: ...
    def save(self, index_dir: str | Path, extra: dict | None = None) -> None: ...
    def load(self, index_dir: str | Path) -> bool: ...
    def __len__(self) -> int: ...


class NumpyStore:
    backend = "numpy"

    def __init__(self, dim: int) -> None:
        self.dim = dim
        self.chunks: list[Chunk] = []
        self.matrix: np.ndarray = np.zeros((0, dim), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.chunks)

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if len(chunks) != len(vectors):
            raise ValueError("chunks 与 vectors 数量不一致")
        if not len(chunks):
            return
        vec = vectors.astype(np.float32)
        self.dim = vec.shape[1]
        if len(self.chunks) == 0:
            self.matrix = vec
        else:
            self.matrix = np.vstack([self.matrix, vec])
        self.chunks.extend(chunks)

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> list[tuple[Chunk, float]]:
        if not self.chunks or top_k <= 0:
            return []
        q = query_vec.astype(np.float32).reshape(-1)
        if q.shape[0] != self.matrix.shape[1]:
            raise ValueError(
                f"向量维度不匹配：查询向量 {q.shape[0]} 维，索引 {self.matrix.shape[1]} 维。"
                f"通常是换了 embedding 模型但没重建索引，执行：python -m scripts.ingest --rebuild"
            )
        # 向量已 L2 归一化，点积即余弦相似度
        scores = self.matrix @ q
        k = min(top_k, len(self.chunks))
        idx = np.argpartition(-scores, k - 1)[:k]
        idx = idx[np.argsort(-scores[idx])]
        return [(self.chunks[i], float(scores[i])) for i in idx]

    def save(self, index_dir: str | Path, extra: dict | None = None) -> None:
        out = Path(index_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "vectors.npy", self.matrix)
        with (out / "chunks.jsonl").open("w", encoding="utf-8") as f:
            for c in self.chunks:
                f.write(json.dumps(c.to_dict(), ensure_ascii=False) + "\n")
        meta = {"backend": self.backend, "dim": self.dim, "count": len(self.chunks)}
        if extra:
            meta.update(extra)
        (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")

    def load(self, index_dir: str | Path) -> bool:
        src = Path(index_dir)
        vec_file, chunk_file = src / "vectors.npy", src / "chunks.jsonl"
        if not vec_file.exists() or not chunk_file.exists():
            return False
        self.matrix = np.load(vec_file).astype(np.float32)
        self.chunks = [
            Chunk.from_dict(json.loads(line))
            for line in chunk_file.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        self.dim = self.matrix.shape[1] if self.matrix.size else self.dim
        return True


class ChromaStore:
    backend = "chroma"

    def __init__(self, dim: int, persist_dir: str | Path = "./.chroma") -> None:
        try:
            import chromadb  # noqa: F401
        except ImportError as exc:  # pragma: no cover - 取决于是否装了可选依赖
            raise RuntimeError(
                "未安装 chromadb。请执行 pip install '.[chroma]'，或把 VECTOR_BACKEND 设为 numpy。"
            ) from exc
        self.dim = dim
        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._col = self._client.get_or_create_collection("kb", metadata={"hnsw:space": "cosine"})
        self._chunks: dict[str, Chunk] = {}

    def __len__(self) -> int:
        return self._col.count()

    def add(self, chunks: list[Chunk], vectors: np.ndarray) -> None:
        if not chunks:
            return
        self._col.add(
            ids=[c.chunk_id for c in chunks],
            embeddings=vectors.tolist(),
            documents=[c.text for c in chunks],
            metadatas=[{"doc_id": c.doc_id, "title": c.title, "order": c.order} for c in chunks],
        )
        for c in chunks:
            self._chunks[c.chunk_id] = c

    def search(self, query_vec: np.ndarray, top_k: int = 4) -> list[tuple[Chunk, float]]:
        res = self._col.query(query_embeddings=[query_vec.reshape(-1).tolist()], n_results=top_k)
        out: list[tuple[Chunk, float]] = []
        for cid, dist, doc, meta in zip(
            res["ids"][0], res["distances"][0], res["documents"][0], res["metadatas"][0]
        ):
            chunk = self._chunks.get(cid) or Chunk(
                chunk_id=cid,
                doc_id=str(meta.get("doc_id", "")),
                title=str(meta.get("title", "")),
                text=doc,
                order=int(meta.get("order", 0)),
                meta={},
            )
            out.append((chunk, 1.0 - float(dist)))  # cosine distance -> similarity
        return out

    def save(self, index_dir: str | Path, extra: dict | None = None) -> None:  # chroma 自己持久化
        return None

    def load(self, index_dir: str | Path) -> bool:
        return len(self) > 0


def build_store(backend: str, dim: int, index_dir: str) -> VectorStore:
    """只创建空的向量库实例；是否从磁盘加载由 KnowledgeBase 决定。"""
    if backend == "numpy":
        return NumpyStore(dim=dim)
    if backend == "chroma":
        return ChromaStore(dim=dim, persist_dir=index_dir)
    raise ValueError(f"未知的 vector_backend: {backend}")
