"""检索阈值标定：换 embedding 模型后，MIN_SCORE 必须重新算，不能沿用旧值。

原理很简单：把「该命中的问题」和「完全无关的问题」各跑一遍，看两组 top1 分数能不能分开，
取中间值当门槛。分不开就说明模型区分度不够，得换模型或加 rerank。

用法：
    python -m scripts.calibrate          # 只打印
    python -m scripts.calibrate --write   # 顺带把建议值写进 .env
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.rag.embedder import build_embedder_from_settings
from app.rag.retriever import KnowledgeBase
from app.rag.store import build_store

ROOT = Path(__file__).resolve().parents[1]


def pct(values: list[float], p: float) -> float:
    if not values:
        return 0.0
    v = sorted(values)
    return v[min(len(v) - 1, max(0, int(round(p / 100 * (len(v) - 1)))))]


async def main(write: bool) -> None:
    s = get_settings()
    embedder = build_embedder_from_settings(s)
    kb = KnowledgeBase(
        embedder,
        build_store(s.vector_backend, s.embed_dim or 1, s.index_dir),
        s.index_dir,
        lexical_weight=s.lexical_weight,
    )
    if not kb.load_index() or kb.size == 0:
        print("没有可用索引，先建：python -m scripts.ingest --rebuild")
        return

    on_topic = json.loads((ROOT / "eval" / "questions.json").read_text(encoding="utf-8"))
    off_topic = json.loads((ROOT / "eval" / "off_topic.json").read_text(encoding="utf-8"))

    hit_rows: list[tuple[str, float]] = []
    for case in on_topic:
        hits = await kb.retrieve(case["q"], top_k=1)
        hit_rows.append((case["q"], hits[0].score if hits else 0.0))

    off_rows: list[tuple[str, float]] = []
    for q in off_topic:
        hits = await kb.retrieve(q, top_k=1)
        off_rows.append((q, hits[0].score if hits else 0.0))

    hit_scores = [s for _, s in hit_rows]
    off_scores = [s for _, s in off_rows]

    print(f"向量模型：{s.embed_provider} / {s.embed_model} / {kb.store.dim} 维"
          f" / lexical_weight={s.lexical_weight}")
    print(f"命中题 {len(hit_scores)} 条，无关题 {len(off_scores)} 条\n")

    print("命中题分数分布："
          f"min={min(hit_scores):.3f}  p10={pct(hit_scores,10):.3f}  "
          f"中位={pct(hit_scores,50):.3f}  max={max(hit_scores):.3f}")
    print("无关题分数分布："
          f"min={min(off_scores):.3f}  p50={pct(off_scores,50):.3f}  "
          f"p90={pct(off_scores,90):.3f}  max={max(off_scores):.3f}\n")

    lo = min(hit_scores)
    hi = max(off_scores)
    print("最容易被漏掉的命中题（分最低）：")
    for q, sc in sorted(hit_rows, key=lambda x: x[1])[:3]:
        print(f"  {sc:.3f}  {q}")
    print("最容易被误判的无关题（分最高）：")
    for q, sc in sorted(off_rows, key=lambda x: -x[1])[:3]:
        print(f"  {sc:.3f}  {q}")
    print()

    if lo > hi:
        suggested = round((lo + hi) / 2, 3)
        print(f"两组可分：命中题最低 {lo:.3f} > 无关题最高 {hi:.3f}")
        print(f"建议 MIN_SCORE = {suggested}（当前 {s.min_score}）")
    else:
        suggested = round(max(0.0, pct(hit_scores, 5) - 0.05), 3)
        print(f"[WARN] 两组重叠：命中题最低 {lo:.3f} <= 无关题最高 {hi:.3f}")
        print("       说明模型对这批语料的区分度不足。三条路：")
        print("       1) 调低 LEXICAL_WEIGHT（真语义模型建议 0~0.05），再跑一次；")
        print("       2) 换更强的 embedding 模型（bge-m3 / text-embedding-3-large）；")
        print("       3) 保留现状，靠 needs_human 兜底，但用户体验会变差。")
        print(f"       先试 MIN_SCORE = {suggested}（偏保守，宁可转人工也不胡编）")

    if write:
        env = ROOT / ".env"
        text = env.read_text(encoding="utf-8") if env.exists() else ""
        if "MIN_SCORE=" in text:
            text = re.sub(r"(?m)^MIN_SCORE=.*$", f"MIN_SCORE={suggested}", text)
        else:
            text = text.rstrip() + f"\nMIN_SCORE={suggested}\n"
        env.write_text(text, encoding="utf-8")
        print(f"\n已写入 {env}")
    else:
        print(f"\n确认后写入：在 .env 里把 MIN_SCORE 改成 {suggested}（或加 --write 自动写）")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true", help="把建议值写回 .env")
    raise SystemExit(__import__("asyncio").run(main(ap.parse_args().write)))
