"""检索效果评测（Recall@K / MRR）。

为什么需要它：改了切块大小、换了 embedding 模型、调了混合权重之后，
必须用同一套题量出"是变好还是变差"，否则优化全靠感觉。

用法：
    python -m scripts.eval_rag            # 用当前配置
    python -m scripts.eval_rag -k 4       # 指定 top-k
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config import get_settings
from app.rag.embedder import build_embedder_from_settings
from app.rag.retriever import KnowledgeBase
from app.rag.store import build_store


async def main(top_k: int) -> None:
    s = get_settings()
    embedder = build_embedder_from_settings(s)
    kb = KnowledgeBase(
        embedder,
        build_store(s.vector_backend, s.embed_dim or 1, s.index_dir),
        s.index_dir,
        lexical_weight=s.lexical_weight,
    )
    if not kb.load_index() or kb.size == 0:
        await kb.build(s.kb_dir)

    cases = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    hit1 = hit3 = sec_hit1 = 0
    mrr = 0.0
    rows: list[tuple[str, bool, int, bool, str]] = []

    for case in cases:
        hits = await kb.retrieve(case["q"], top_k=top_k)
        docs = [h.chunk.doc_id for h in hits]
        rank = docs.index(case["doc"]) + 1 if case["doc"] in docs else 0
        # 片段级：首位命中的小节是否就是期望小节（比文档级更严格，4 篇文档时文档级太容易满分）
        sec_ok = bool(hits) and case["sec"] in hits[0].chunk.title
        hit1 += int(rank == 1)
        hit3 += int(0 < rank <= 3)
        sec_hit1 += int(sec_ok)
        mrr += (1.0 / rank) if rank else 0.0
        rows.append((case["q"], bool(rank), rank, sec_ok, docs[0] if docs else "-"))

    n = len(cases)
    print(f"样本数 {n} · top_k={top_k} · 向量={embedder.name} · 后端={kb.store.backend}")
    print("-" * 76)
    for q, ok, rank, sec_ok, first in rows:
        mark = f"命中#{rank}" if ok else "未命中"
        print(f"{'✓' if sec_ok else '·'} {q:<22} 文档{mark:<9} 片段{'✓' if sec_ok else '✗'}  首位={first}")
    print("-" * 76)
    print(f"文档级 Recall@1 = {hit1 / n:.3f}  Recall@3 = {hit3 / n:.3f}  MRR = {mrr / n:.3f}")
    print(f"片段级 Recall@1 = {sec_hit1 / n:.3f}  （首位片段的所属小节是否正确）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("-k", "--topk", type=int, default=4)
    asyncio.run(main(ap.parse_args().topk))
