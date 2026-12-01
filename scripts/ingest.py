"""重建知识库索引（CLI）。

用法：
    python -m scripts.ingest              # 增量：索引存在就跳过
    python -m scripts.ingest --rebuild    # 全量重建（改了知识库文档后必跑）
"""

from __future__ import annotations

import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.rag.embedder import build_embedder_from_settings
from app.rag.retriever import KnowledgeBase
from app.rag.store import build_store


async def main(rebuild: bool) -> None:
    s = get_settings()
    print(f"向量化：{s.embed_provider} / {s.embed_model} / 维度 {s.embed_dim or '自动'}")
    embedder = build_embedder_from_settings(s)
    store = build_store(s.vector_backend, s.embed_dim or 1, s.index_dir)
    kb = KnowledgeBase(embedder, store, s.index_dir, lexical_weight=s.lexical_weight)

    if not rebuild and kb.load_index() and kb.size > 0:
        print(f"索引已存在：{kb.size} 个片段（加 --rebuild 可强制重建）")
        return

    stats = await kb.build(s.kb_dir)
    meta = kb.index_meta()
    print(f"重建完成：文档 {stats['documents']} 篇 / 片段 {stats['chunks']} 个 / 后端 {stats['backend']}")
    print(f"向量维度：{meta.get('dim')}（{meta.get('embedder')} / {meta.get('model')}）")
    print(f"索引目录：{Path(s.index_dir).resolve()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="重建知识库向量索引")
    parser.add_argument("--rebuild", action="store_true", help="强制全量重建")
    args = parser.parse_args()
    asyncio.run(main(args.rebuild))
