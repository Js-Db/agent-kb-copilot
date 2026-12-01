"""切模型前的「体检」：一条命令查清 chat 通不通、支不支持工具调用、embedding 维度对不对。

用法：
    python -m scripts.doctor

退出码 0 = 全部通过，可以启动服务；非 0 = 至少一项失败，按提示修。
它不会改任何文件，纯只读检查。
"""

from __future__ import annotations

import asyncio
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.config import get_settings
from app.llm import build_llm
from app.llm.base import LLMError
from app.rag.embedder import build_embedder_from_settings

OK, FAIL, WARN = "[ OK ]", "[FAIL]", "[WARN]"
KB_SEARCH_TOOL = {
    "type": "function",
    "function": {
        "name": "kb_search",
        "description": "检索企业知识库。凡是回答产品、计费、售后政策类问题，必须先调用本工具。",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "检索关键词"}},
            "required": ["query"],
        },
    },
}


def mask(secret: str) -> str:
    if not secret:
        return "(空)"
    return secret[:6] + "…" + secret[-4:] if len(secret) > 12 else "***"


def show_config(s) -> None:
    print("=" * 66)
    print("配置检查")
    print("=" * 66)
    print(f"  LLM      provider={s.llm_provider}  model={s.llm_model}")
    print(f"           base_url={s.openai_base_url}  key={mask(s.openai_api_key)}  timeout={s.llm_timeout_s}s")
    print(f"  EMBED    provider={s.embed_provider}  model={s.embed_model}  dim={s.embed_dim or '自动'}")
    if s.embed_provider == "hash":
        print("           base_url=(本地哈希，不走网络)  batch=—")
    else:
        print(f"           base_url={s.embed_base_url or s.openai_base_url}  "
              f"key={mask(s.embed_api_key or s.openai_api_key)}  batch={s.embed_batch_size}")
    print(f"  检索     top_k={s.top_k}  min_score={s.min_score}  lexical_weight={s.lexical_weight}")
    print(f"  索引     {s.index_dir}")
    if s.llm_provider == "mock":
        print(f"  {WARN} LLM_PROVIDER=mock：第 1、2 项测的是本地策略机，不代表真模型。")
    if s.embed_provider == "hash":
        print(f"  {WARN} EMBED_PROVIDER=hash：第 3 项测的是本地哈希，检索仍是字面匹配，"
              f"不懂同义词。要真语义请切 openai（见 docs/05）。")
    if s.embed_provider == "openai" and not s.embed_base_url and "deepseek" in s.openai_base_url:
        print(f"  {WARN} EMBED_BASE_URL 为空，会借用 chat 的 base_url；"
              f"DeepSeek 不提供 /embeddings，请单独配置。")


async def check_chat(s) -> bool:
    print("\n[1/4] chat 连通性")
    llm = build_llm(s)
    try:
        t0 = time.perf_counter()
        resp = await llm.chat([{"role": "user", "content": "只回复两个字：收到"}], temperature=0)
        cost = (time.perf_counter() - t0) * 1000
    except LLMError as exc:
        print(f"  {FAIL} 调用失败：{exc}")
        return False
    except Exception as exc:  # noqa: BLE001
        print(f"  {FAIL} 调用异常：{type(exc).__name__}: {exc}")
        return False
    print(f"  {OK} {cost:.0f}ms 返回：{resp.content[:60] or '(空内容，模型只回了 tool_calls)'!r}")
    if cost > 8000:
        print(f"  {WARN} 首字较慢，建议把 LLM_TIMEOUT_S 调到 {int(cost / 1000) + 30}s 以上")
    return True


async def check_tool_calling(s) -> bool:
    print("\n[2/4] 工具调用（function calling）")
    llm = build_llm(s)
    try:
        resp = await llm.chat(
            [{"role": "user", "content": "退款要扣手续费吗？"}],
            tools=[KB_SEARCH_TOOL],
            temperature=0,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  {FAIL} 请求失败：{type(exc).__name__}: {exc}")
        return False
    if resp.tool_calls:
        tc = resp.tool_calls[0]
        print(f"  {OK} 模型主动调用了 {tc.name}，参数 {json.dumps(tc.arguments, ensure_ascii=False)}")
        return True
    print(f"  {FAIL} 模型没有返回 tool_calls，直接作答：{(resp.content or '')[:60]!r}")
    print("         说明该模型/该接口不支持 function calling，Agent 会退化成纯问答。")
    print("         处理：换支持 tools 的模型（deepseek-chat / qwen-plus / gpt-4o-mini 等），"
          "或改用「提示词约定 JSON 动作」的兜底方案。")
    return False


async def check_embedding(s) -> tuple[bool, int]:
    print("\n[3/4] embedding 服务")
    emb = build_embedder_from_settings(s)
    texts = ["退款规则：7 天无理由退款", "退款政策与时限说明", "服务器机房温度监控报警阈值"]
    try:
        t0 = time.perf_counter()
        mat = await emb.embed(texts)
        cost = (time.perf_counter() - t0) * 1000
    except Exception as exc:  # noqa: BLE001
        print(f"  {FAIL} 调用失败：{type(exc).__name__}: {exc}")
        return False, 0

    dim = mat.shape[1]
    sim_rel = float(mat[0] @ mat[1])
    sim_irr = float(mat[0] @ mat[2])
    print(f"  {OK} {cost:.0f}ms 返回 {mat.shape[0]} 条 / {dim} 维")
    print(f"       相关文本相似度 {sim_rel:.3f}，无关文本 {sim_irr:.3f}", end="  ")
    if sim_rel > sim_irr:
        print("→ 合理")
    else:
        print(f"→ {WARN} 反常：模型可能没工作，或返回的是占位向量")

    if s.embed_dim and dim != s.embed_dim:
        print(f"  {FAIL} 维度不符：EMBED_DIM={s.embed_dim}，模型实际 {dim} 维。"
              f"把 EMBED_DIM 改成 {dim}（或 0 关闭校验）。")
        return False, dim
    return True, dim


def check_index(s, dim: int) -> bool:
    print("\n[4/4] 索引与配置是否一致")
    meta_file = Path(s.index_dir) / "meta.json"
    if not meta_file.exists():
        print(f"  {WARN} 还没有索引，启动时会自动建；也可以先跑 python -m scripts.ingest --rebuild")
        return True
    meta = json.loads(meta_file.read_text(encoding="utf-8"))
    print(f"       索引：{meta.get('count')} 片段 / {meta.get('dim')} 维 / "
          f"{meta.get('embedder')} / {meta.get('model')} / 建于 {meta.get('built_at')}")
    problems = []
    if dim and meta.get("dim") and dim != meta["dim"]:
        problems.append(f"维度 {meta['dim']} → {dim}")
    if meta.get("embedder") and meta["embedder"] != s.embed_provider:
        problems.append(f"向量器 {meta['embedder']} → {s.embed_provider}")
    if meta.get("model") and s.embed_provider == "openai" and meta["model"] != s.embed_model:
        problems.append(f"模型 {meta['model']} → {s.embed_model}")
    if problems:
        print(f"  {FAIL} 索引与当前配置不匹配：{'；'.join(problems)}")
        print("         必须重建：python -m scripts.ingest --rebuild")
        return False
    print(f"  {OK} 一致")
    return True


async def main() -> int:
    s = get_settings()
    show_config(s)
    results = [
        await check_chat(s),
        await check_tool_calling(s),
    ]
    emb_ok, dim = await check_embedding(s)
    results.append(emb_ok)
    results.append(check_index(s, dim))

    passed = sum(1 for r in results if r)
    print("\n" + "=" * 66)
    print(f"结论：{passed}/{len(results)} 项通过")
    if passed == len(results):
        print("可以启动服务：uvicorn app.main:create_app --factory --port 8000")
        if s.min_score == 0.16 and s.embed_provider == "openai":
            print(f"{WARN} MIN_SCORE 还是 hash 时代的 0.16，换真模型后请跑：python -m scripts.calibrate")
    else:
        print("按上面的 [FAIL] 提示修完再跑一次本命令。")
    print("=" * 66)
    return 0 if passed == len(results) else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
