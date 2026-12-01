"""离线 Mock 模型：没有 API Key 也能把整条 Agent 链路跑通。

它不是"假数据糊弄"，而是一个确定性的策略机：
按关键词决定调哪个工具 → 拿到工具结果后组织回答 → 知识库没命中就自动转工单。
用途有三个：
1. 单元测试不依赖外网、不受模型随机性影响；
2. 面试现场断网时照样能演示完整链路；
3. 给我们一个"正确答案"的对照组，用来验证真实模型的表现。
"""

from __future__ import annotations

import asyncio
import json
import re
from typing import Any

from .base import LLMClient, LLMResponse, ToolCall

ORDER_KEYWORDS = ("订单", "物流", "快递", "发货", "到货", "签收", "退款进度")
HUMAN_KEYWORDS = ("人工", "投诉", "报修", "故障", "工单", "主管", "转接")
ORDER_ID_RE = re.compile(r"[A-Za-z]{2}\d{6,}")


def _short(text: str, limit: int = 110) -> str:
    text = " ".join(text.split())
    for sep in ("。", "\n", "；"):
        if sep in text:
            text = text.split(sep)[0]
            break
    return text[:limit] + ("…" if len(text) > limit else "")


class MockLLM(LLMClient):
    provider = "mock"

    def __init__(self, latency_ms: float = 0.0) -> None:
        self.latency_ms = latency_ms
        self._seq = 0

    def _new_id(self) -> str:
        self._seq += 1
        return f"mock_call_{self._seq}"

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        if self.latency_ms:
            await asyncio.sleep(self.latency_ms / 1000)
        last = messages[-1]
        if last.get("role") == "tool":
            return self._compose(messages)
        return self._plan(messages)

    # ------------------------------------------------------------- 决策
    def _plan(self, messages: list[dict[str, Any]]) -> LLMResponse:
        query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                query = m.get("content", "")
                break

        if any(k in query for k in ORDER_KEYWORDS):
            m = ORDER_ID_RE.search(query)
            if m:
                return self._call("order_query", {"order_id": m.group(0).upper()})
            return LLMResponse(
                content="可以的，请提供订单号（形如 SO202611001），我马上帮你查物流和售后进度。"
            )

        if any(k in query for k in HUMAN_KEYWORDS):
            return self._call(
                "ticket_create",
                {
                    "title": query[:40],
                    "detail": f"用户原话：{query}",
                    "priority": "high" if any(k in query for k in ("投诉", "故障")) else "normal",
                },
            )

        return self._call("kb_search", {"query": query, "top_k": 4})

    # ------------------------------------------------------------- 组织回答
    def _compose(self, messages: list[dict[str, Any]]) -> LLMResponse:
        since_user: list[dict[str, Any]] = []
        for m in reversed(messages):
            if m.get("role") == "user":
                break
            since_user.append(m)
        since_user.reverse()

        results: list[tuple[str, dict[str, Any]]] = []
        for m in since_user:
            if m.get("role") != "tool":
                continue
            try:
                data = json.loads(m.get("content") or "{}")
            except json.JSONDecodeError:
                data = {"raw": m.get("content", "")}
            results.append((m.get("name", ""), data))

        names = [n for n, _ in results]
        query = ""
        for m in reversed(messages):
            if m.get("role") == "user":
                query = m.get("content", "")
                break

        # 知识库零命中且还没建工单 -> 自动升级转人工（任务编排的体现）
        for name, data in results:
            if name == "kb_search" and not data.get("hits") and "ticket_create" not in names:
                return self._call(
                    "ticket_create",
                    {
                        "title": f"知识库未覆盖：{query[:30]}",
                        "detail": f"用户提问：{query}\n知识库检索无相关内容，需人工确认。",
                        "priority": "normal",
                    },
                )

        lines: list[str] = []
        for name, data in results:
            if str(data.get("raw", "")).startswith("ERROR"):
                lines.append(f"（工具 {name} 调用失败，已记录）")

            if name == "kb_search":
                hits = data.get("hits") or []
                if hits:
                    lines.append("我在知识库里查到了相关说明：")
                    for i, h in enumerate(hits[:2], start=1):
                        lines.append(f"[{i}] 《{h.get('title', '未命名')}》：{_short(h.get('snippet', ''))}")
                else:
                    lines.append("知识库里暂时没有找到对应的说明。")

            elif name == "order_query":
                if data.get("found"):
                    lines.append(
                        f"订单 {data.get('order_id')} 当前状态：{data.get('status')}；"
                        f"物流：{data.get('logistics')}；"
                        f"售后申请截止：{data.get('refund_deadline')}。"
                    )
                else:
                    lines.append(f"没有查到订单 {data.get('order_id')}，麻烦核对一下订单号是否为 12 位（形如 SO202611001）。")

            elif name == "ticket_create":
                if data.get("created"):
                    lines.append(
                        f"已经为你提交人工工单 {data.get('ticket_id')}"
                        f"（优先级：{data.get('priority')}），客服同事会在 2 小时内联系你。"
                    )

        if not lines:
            lines.append("我暂时无法确认这个问题的答案，已建议转人工处理。")
        return LLMResponse(content="\n".join(lines))

    def _call(self, name: str, args: dict[str, Any]) -> LLMResponse:
        return LLMResponse(
            content="",
            tool_calls=[ToolCall(id=self._new_id(), name=name, arguments=args)],
        )
