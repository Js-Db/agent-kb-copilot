"""Agent 主循环（ReAct 的最小实现）：Thought → Action → Observation → 再 Thought。

一图说清：
    user 提问
      → [LLM] 决定：调工具 or 直接回答
      → 调工具 → 把结果塞回对话（role=tool）
      → 再问 LLM（它现在"看得见"工具结果了）
      → 直到给出最终回答，或超过 max_steps（防死循环）

面试最容易被追问的三点，都在这里：
1. 为什么要有 max_steps？—— 模型可能反复调同一个工具，必须有硬上限 + 降级策略。
2. 工具报错怎么办？—— 错误作为 observation 回灌，让模型自己决定重试还是转人工。
3. 怎么判断回答可信？—— grounded 标记 + 引用来源 + 低分转人工，三道闸。
"""

from __future__ import annotations

import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from ..config import Settings
from ..llm.base import LLMClient, LLMError
from ..tools.registry import ToolRegistry
from .memory import SessionMemory
from .prompts import SYSTEM_PROMPT

FALLBACK_ANSWER = "这个问题我需要请人工同事确认，已经帮你记录下来，稍后会有专人与你联系。"


@dataclass
class AgentResult:
    answer: str
    citations: list[dict[str, Any]] = field(default_factory=list)
    tool_trace: list[dict[str, Any]] = field(default_factory=list)
    grounded: bool = False
    needs_human: bool = False
    steps: int = 0
    latency_ms: float = 0.0
    provider: str = ""


class AgentRuntime:
    def __init__(
        self,
        llm: LLMClient,
        registry: ToolRegistry,
        memory: SessionMemory,
        settings: Settings,
        system_prompt: str = SYSTEM_PROMPT,
    ) -> None:
        self.llm = llm
        self.registry = registry
        self.memory = memory
        self.settings = settings
        self.system_prompt = system_prompt

    async def run(self, message: str, session_id: str = "default") -> AgentResult:
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [{"role": "system", "content": self.system_prompt}]
        messages.extend(self.memory.history(session_id))
        messages.append({"role": "user", "content": message})

        trace: list[dict[str, Any]] = []
        answer = ""
        steps = 0
        llm_failed = False

        for step in range(1, self.settings.max_steps + 1):
            steps = step
            try:
                resp = await self.llm.chat(
                    messages,
                    tools=self.registry.specs(),
                    temperature=self.settings.llm_temperature,
                )
            except LLMError as exc:
                llm_failed = True
                trace.append({"name": "__llm__", "args": {}, "ok": False, "latency_ms": 0.0,
                              "output_preview": str(exc)[:200]})
                break

            if not resp.wants_tool:
                answer = (resp.content or "").strip()
                break

            messages.append(
                {
                    "role": "assistant",
                    "content": resp.content or "",
                    "tool_calls": [
                        {
                            "id": tc.id,
                            "type": "function",
                            "function": {"name": tc.name, "arguments": json.dumps(tc.arguments, ensure_ascii=False)},
                        }
                        for tc in resp.tool_calls
                    ],
                }
            )

            for tc in resp.tool_calls:
                t0 = time.perf_counter()
                ok, output = await self.registry.call(tc.name, tc.arguments)
                cost = (time.perf_counter() - t0) * 1000
                trace.append(
                    {
                        "name": tc.name,
                        "args": tc.arguments,
                        "ok": ok,
                        "latency_ms": round(cost, 2),
                        "output_preview": output[:200],
                        "output": output,
                    }
                )
                messages.append(
                    {"role": "tool", "tool_call_id": tc.id, "name": tc.name, "content": output}
                )
        else:
            # 走到这里说明 max_steps 用尽仍未收敛 —— 典型是模型在工具之间打转
            trace.append({"name": "__guard__", "args": {}, "ok": False, "latency_ms": 0.0,
                          "output_preview": f"达到最大步数 {self.settings.max_steps}"})

        if not answer:
            answer = FALLBACK_ANSWER

        citations = self._collect_citations(trace)
        ticket_created = any(
            t["name"] == "ticket_create" and t["ok"] and '"created": true' in (t.get("output") or "")
            for t in trace
        )
        order_ok = any(t["name"] == "order_query" and t["ok"] and '"found": true' in (t.get("output") or "") for t in trace)
        grounded = bool(citations) or order_ok
        # 三道闸：工具建了工单 / 模型挂了 / 拿不出任何依据 -> 都必须转人工
        needs_human = bool(ticket_created or llm_failed or not grounded)

        self.memory.append(session_id, "user", message)
        self.memory.append(session_id, "assistant", answer)

        return AgentResult(
            answer=answer,
            citations=citations,
            tool_trace=trace,
            grounded=grounded,
            needs_human=needs_human,
            steps=steps,
            latency_ms=round((time.perf_counter() - started) * 1000, 2),
            provider=self.llm.provider,
        )

    @staticmethod
    def _collect_citations(trace: list[dict[str, Any]]) -> list[dict[str, Any]]:
        """从工具轨迹里抽出引用来源。

        模型一轮里可能检索多次（先查「退款」再查「退款 手续费」），同一片段会被召回多次；
        这里按 (doc_id, title) 去重并保留最高分，否则响应里全是重复引用，既啰嗦又不严谨。
        """
        best: dict[tuple[str, str], dict[str, Any]] = {}
        for t in trace:
            if t["name"] != "kb_search" or not t["ok"]:
                continue
            try:
                data = json.loads(t.get("output") or "{}")
            except json.JSONDecodeError:
                continue
            for hit in data.get("hits", []) or []:
                item = {
                    "doc_id": hit.get("doc_id", ""),
                    "title": hit.get("title", ""),
                    "snippet": hit.get("snippet", ""),
                    "score": float(hit.get("score", 0.0)),
                }
                key = (item["doc_id"], item["title"])
                if key not in best or item["score"] > best[key]["score"]:
                    best[key] = item
        return sorted(best.values(), key=lambda c: c["score"], reverse=True)


def new_trace_id() -> str:
    return uuid.uuid4().hex[:12]
