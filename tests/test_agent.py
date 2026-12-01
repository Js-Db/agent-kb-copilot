"""Agent 编排测试：覆盖"正常回答 / 查业务系统 / 转人工 / 死循环 / 模型故障"五种路径。"""

from __future__ import annotations

import pytest

from app.agent.loop import FALLBACK_ANSWER, AgentRuntime
from app.llm.base import LLMError, LLMResponse, ToolCall


async def test_kb_question_is_grounded_with_citations(services):
    res = await services.agent.run("专业版一年多少钱？", session_id="s1")
    assert res.grounded is True
    assert res.citations, "回答必须带知识库引用"
    assert "12,800" in res.answer or "12800" in res.answer
    assert res.steps == 2  # 第 1 步检索，第 2 步作答
    assert [t["name"] for t in res.tool_trace] == ["kb_search"]
    assert res.needs_human is False


async def test_order_question_uses_business_tool(services):
    res = await services.agent.run("帮我查一下订单 SO202611001 的物流", session_id="s2")
    assert res.grounded is True
    assert "顺丰" in res.answer
    assert res.tool_trace[0]["name"] == "order_query"
    assert res.tool_trace[0]["ok"] is True


async def test_missing_order_id_asks_user(services):
    res = await services.agent.run("我的订单到哪了", session_id="s3")
    assert res.steps == 1
    assert "订单号" in res.answer
    assert res.needs_human is True  # 没有依据 -> 标记需人工跟进


async def test_no_kb_hit_escalates_to_ticket(services, tmp_path):
    res = await services.agent.run("火星殖民地的报销流程是什么", session_id="s4")
    names = [t["name"] for t in res.tool_trace]
    assert names == ["kb_search", "ticket_create"]
    assert res.steps == 3
    assert res.needs_human is True
    assert "工单" in res.answer
    assert (tmp_path / "tickets.jsonl").exists()


async def test_max_steps_guard(services):
    class LoopLLM:
        provider = "loop"

        async def chat(self, messages, tools=None, temperature=0.0):
            return LLMResponse(content="", tool_calls=[ToolCall(id="c1", name="kb_search", arguments={"query": "x"})])

    agent = AgentRuntime(LoopLLM(), services.registry, services.memory, services.settings)
    res = await agent.run("随便问问", session_id="s5")
    assert res.steps == services.settings.max_steps
    assert res.answer == FALLBACK_ANSWER
    assert any(t["name"] == "__guard__" for t in res.tool_trace)


async def test_llm_failure_degrades_gracefully(services):
    class BrokenLLM:
        provider = "broken"

        async def chat(self, messages, tools=None, temperature=0.0):
            raise LLMError("connect timeout")

    agent = AgentRuntime(BrokenLLM(), services.registry, services.memory, services.settings)
    res = await agent.run("套餐多少钱", session_id="s6")
    assert res.answer == FALLBACK_ANSWER
    assert res.needs_human is True
    assert any(t["name"] == "__llm__" and t["ok"] is False for t in res.tool_trace)


async def test_memory_is_injected_into_next_turn(services):
    captured: list[list[dict]] = []

    class CaptureLLM:
        provider = "capture"

        async def chat(self, messages, tools=None, temperature=0.0):
            captured.append([dict(m) for m in messages])
            return LLMResponse(content="好的")

    agent = AgentRuntime(CaptureLLM(), services.registry, services.memory, services.settings)
    await agent.run("第一句话", session_id="m1")
    await agent.run("第二句话", session_id="m1")

    second = captured[-1]
    roles = [m["role"] for m in second]
    assert roles[0] == "system"
    assert "第一句话" in [m["content"] for m in second if m["role"] == "user"]
    assert second[-1]["content"] == "第二句话"


async def test_memory_window_is_bounded(services):
    mem = services.memory
    for i in range(20):
        mem.append("k", "user", f"q{i}")
        mem.append("k", "assistant", f"a{i}")
    hist = mem.history("k")
    assert len(hist) == services.settings.session_max_turns * 2
    assert hist[-1]["content"] == "a19"
    mem.clear("k")
    assert mem.history("k") == []


async def test_unparsable_tool_args_become_error_observation(services):
    class BadArgsLLM:
        provider = "bad"

        def __init__(self):
            self.calls = 0

        async def chat(self, messages, tools=None, temperature=0.0):
            self.calls += 1
            if self.calls == 1:
                return LLMResponse(
                    content="", tool_calls=[ToolCall(id="c1", name="order_query", arguments={"__raw__": "{bad json"})]
                )
            return LLMResponse(content="抱歉，我重新确认一下你的订单号。")

    agent = AgentRuntime(BadArgsLLM(), services.registry, services.memory, services.settings)
    res = await agent.run("查订单", session_id="s7")
    assert res.tool_trace[0]["ok"] is False
    assert "订单号" in res.answer


def test_prompt_contains_hard_constraints():
    from app.agent.prompts import SYSTEM_PROMPT

    for kw in ("kb_search", "order_query", "ticket_create", "不得编造"):
        assert kw in SYSTEM_PROMPT
