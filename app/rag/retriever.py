"""检索层：向量召回 + 关键词加权的混合打分。

纯向量召回在中文短查询上常把"字面不同但意思近"的段落排太高，
加一点关键词覆盖率（lexical overlap）作为先验，能把"含确切条款号/产品名"的片段顶上来。
这是最小成本的"重排"，也是面试里很好讲的一个优化点。
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

from .chunker import Chunk, chunk_documents
from .embedder import Embedder, tokenize
from .loader import load_documents
from .store import VectorStore

LEXICAL_WEIGHT = 0.15


@dataclass
class Hit:
    chunk: Chunk
    score: float
    vector_score: float
    lexical_score: float

    def to_dict(self) -> dict:
        return {
            "doc_id": self.chunk.doc_id,
            "title": self.chunk.title,
            "chunk_id": self.chunk.chunk_id,
            "snippet": self.chunk.text[:400],
            "score": round(self.score, 4),
        }


class KnowledgeBase:
    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore,
        index_dir: str | Path,
        lexical_weight: float = LEXICAL_WEIGHT,
    ) -> None:
        self.embedder = embedder
        self.store = store
        self.index_dir = Path(index_dir)
        # 词面覆盖率权重：hash 词面向量靠它补语义；换真语义向量后应显著调低（见 docs/05）
        self.lexical_weight = max(0.0, min(1.0, lexical_weight))

    async def build(self, kb_dir: str | Path) -> dict:
        """全量重建索引：读文档 -> 切块 -> 统计 IDF -> 向量化 -> 入向量库 -> 落盘。"""
        docs = load_documents(kb_dir)
        chunks = chunk_documents(docs)
        texts = [c.text for c in chunks]

        fitter = getattr(self.embedder, "fit", None)
        if callable(fitter):          # 只有 hash 这类词频向量器需要先统计语料
            fitter(texts)

        vectors = await self.embedder.embed(texts)

        if self.store.backend == "numpy":
            from .store import NumpyStore

            store = NumpyStore(dim=vectors.shape[1] if len(vectors) else self.embedder.dim)
        else:
            from .store import ChromaStore

            store = ChromaStore(dim=self.embedder.dim or 256, persist_dir=str(self.index_dir))

        store.add(chunks, vectors)
        store.save(
            self.index_dir,
            extra={
                "embedder": self.embedder.name,
                "model": getattr(self.embedder, "model", None),
                "built_at": time.strftime("%Y-%m-%d %H:%M:%S"),
            },
        )
        self.store = store
        self._save_embedder_state()
        return {"documents": len(docs), "chunks": len(chunks), "backend": store.backend}

    def load_index(self) -> bool:
        """从磁盘恢复索引（含 IDF 统计），成功返回 True。"""
        ok = self.store.load(self.index_dir)
        if not ok:
            return False
        self._load_embedder_state()
        self._check_index_matches_embedder()
        return True

    def index_meta(self) -> dict:
        meta_file = self.index_dir / "meta.json"
        if not meta_file.exists():
            return {}
        try:
            return json.loads(meta_file.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return {}

    def _check_index_matches_embedder(self) -> None:
        """换了模型却忘重建索引，是切模型最常见的事故，这里提前把它拦下来。"""
        meta = self.index_meta()
        if not meta:
            return
        old_embedder = meta.get("embedder")
        old_model = meta.get("model")
        if old_embedder and old_embedder != self.embedder.name:
            raise RuntimeError(
                f"索引是用 {old_embedder} 建的，当前配置是 {self.embedder.name}，"
                f"两套向量不可混用。请重建索引：python -m scripts.ingest --rebuild"
            )
        cur_model = getattr(self.embedder, "model", None)
        if old_model and cur_model and old_model != cur_model:
            raise RuntimeError(
                f"索引是用模型 {old_model} 建的，当前配置是 {cur_model}。"
                f"请重建索引：python -m scripts.ingest --rebuild"
            )

    # ---- 词频向量的语料统计要跟着索引一起持久化，否则重启后打分口径会变 ----
    @property
    def _state_file(self) -> Path:
        return self.index_dir / "embedder.json"

    def _save_embedder_state(self) -> None:
        getter = getattr(self.embedder, "state", None)
        if not callable(getter):
            return
        self.index_dir.mkdir(parents=True, exist_ok=True)
        self._state_file.write_text(
            json.dumps(getter(), ensure_ascii=False), encoding="utf-8"
        )

    def _load_embedder_state(self) -> None:
        setter = getattr(self.embedder, "load_state", None)
        if not callable(setter) or not self._state_file.exists():
            return
        try:
            setter(json.loads(self._state_file.read_text(encoding="utf-8")))
        except (json.JSONDecodeError, TypeError, ValueError):
            pass  # 统计文件损坏时退回默认权重，不影响检索可用性

    async def retrieve(self, query: str, top_k: int = 4) -> list[Hit]:
        if not len(self.store):
            return []
        q_vec = (await self.embedder.embed([query]))[0]
        candidates = self.store.search(q_vec, top_k=max(top_k * 3, top_k))
        q_tokens = set(tokenize(query))
        hits: list[Hit] = []
        for chunk, vec_score in candidates:
            if q_tokens:
                c_tokens = set(tokenize(chunk.text))
                lexical = len(q_tokens & c_tokens) / len(q_tokens)
            else:
                lexical = 0.0
            final = vec_score * (1 - self.lexical_weight) + lexical * self.lexical_weight
            hits.append(Hit(chunk, final, vec_score, lexical))
        hits.sort(key=lambda h: h.score, reverse=True)
        return hits[:top_k]

    @property
    def size(self) -> int:
        return len(self.store)


def build_context(hits: list[Hit]) -> str:
    """把检索结果拼成给大模型看的"参考资料"，带编号方便模型引用。"""
    if not hits:
        return ""
    blocks = []
    for i, h in enumerate(hits, 1):
        blocks.append(f"[{i}] 来源：{h.chunk.title}（{h.chunk.doc_id}）\n{h.chunk.text}")
    return "\n\n".join(blocks)
