"""工具实现：知识库检索、订单查询、创建工单。

三个工具刚好覆盖 Agent 的三种能力：
- kb_search     读私有知识（RAG）
- order_query   读业务系统（外部 API / 数据库的替身）
- ticket_create 写业务系统（有副作用的操作，需要额外校验）
"""

from __future__ import annotations

import json
import time
from pathlib import Path

from ..rag.retriever import KnowledgeBase
from .registry import Tool, ToolRegistry

# ---------------------------------------------------------------- kb_search


def make_kb_search_tool(kb: KnowledgeBase, default_top_k: int = 4, min_score: float = 0.12) -> Tool:
    async def _kb_search(query: str, top_k: int = default_top_k) -> str:
        hits = await kb.retrieve(query, top_k=top_k)
        kept = [h for h in hits if h.score >= min_score]
        if not kept:
            return json.dumps(
                {
                    "query": query,
                    "hits": [],
                    "note": f"知识库无相关内容（最高相似度 {hits[0].score:.3f} < 阈值 {min_score}）",
                },
                ensure_ascii=False,
            )
        return json.dumps(
            {"query": query, "hits": [h.to_dict() for h in kept]}, ensure_ascii=False
        )

    return Tool(
        name="kb_search",
        description=(
            "检索公司内部知识库（产品说明、计费规则、售后政策、操作指引）。"
            "凡是回答产品/政策/流程类问题，必须先调用本工具，禁止凭记忆作答。"
        ),
        parameters={
            "query": {"type": "string", "description": "检索语句，用用户原话中的关键名词"},
            "top_k": {"type": "integer", "description": "返回片段数，默认 4"},
        },
        func=_kb_search,
        required=["query"],
    )


# --------------------------------------------------------------- order_query


def make_order_query_tool(orders_file: str) -> Tool:
    path = Path(orders_file)

    def _order_query(order_id: str) -> str:
        if not path.exists():
            return json.dumps({"error": f"订单数据文件不存在：{path}"}, ensure_ascii=False)
        orders = json.loads(path.read_text(encoding="utf-8"))
        for o in orders:
            if str(o.get("order_id")).upper() == order_id.strip().upper():
                return json.dumps({"found": True, **o}, ensure_ascii=False)
        return json.dumps({"found": False, "order_id": order_id, "order_id_hint": "请向用户核对订单号"}, ensure_ascii=False)

    return Tool(
        name="order_query",
        description="按订单号查询订单状态、物流、金额、售后截止日期。用户提到订单/物流/发货/退款进度时调用。",
        parameters={"order_id": {"type": "string", "description": "订单号，形如 SO202611001"}},
        func=_order_query,
        required=["order_id"],
    )


# ------------------------------------------------------------- ticket_create

_PRIORITIES = {"low", "normal", "high"}


def make_ticket_create_tool(tickets_file: str) -> Tool:
    path = Path(tickets_file)

    def _ticket_create(title: str, detail: str, priority: str = "normal") -> str:
        if priority not in _PRIORITIES:
            raise ValueError(f"priority 只能是 {sorted(_PRIORITIES)}")
        if not title.strip():
            raise ValueError("title 不能为空")
        path.parent.mkdir(parents=True, exist_ok=True)
        ticket_id = f"TC{int(time.time() * 1000) % 10_000_000:07d}"
        record = {
            "ticket_id": ticket_id,
            "title": title.strip()[:120],
            "detail": detail.strip()[:800],
            "priority": priority,
            "status": "open",
            "created_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        }
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return json.dumps({"created": True, **record}, ensure_ascii=False)

    return Tool(
        name="ticket_create",
        description=(
            "创建人工工单并转交客服同事。当知识库没有答案、用户明确要求人工、"
            "或涉及退款/投诉/故障等需要人工介入的事项时调用。"
        ),
        parameters={
            "title": {"type": "string", "description": "一句话概括问题，不超过 40 字"},
            "detail": {"type": "string", "description": "问题详情，包含用户原话与已查到的事实"},
            "priority": {"type": "string", "description": "low / normal / high，默认 normal"},
        },
        func=_ticket_create,
        required=["title", "detail"],
    )


def build_registry(
    kb: KnowledgeBase, *, orders_file: str, tickets_file: str, top_k: int = 4, min_score: float = 0.12
) -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(make_kb_search_tool(kb, default_top_k=top_k, min_score=min_score))
    reg.register(make_order_query_tool(orders_file))
    reg.register(make_ticket_create_tool(tickets_file))
    return reg
