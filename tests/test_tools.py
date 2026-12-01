"""工具层测试：参数校验、异常收敛、外部数据读写。"""

from __future__ import annotations

import json

import pytest

from app.tools.core import make_order_query_tool, make_ticket_create_tool
from app.tools.registry import ToolRegistry


def test_registry_rejects_duplicate_name():
    from app.tools.registry import Tool

    reg = ToolRegistry()
    t = Tool(name="x", description="d", parameters={}, func=lambda: "ok")
    reg.register(t)
    with pytest.raises(ValueError):
        reg.register(t)


async def test_registry_unknown_tool_returns_error_not_raise(services):
    ok, out = await services.registry.call("not_exists", {})
    assert ok is False
    assert out.startswith("ERROR:")


async def test_registry_validation_missing_and_unknown(services):
    ok, out = await services.registry.call("order_query", {})
    assert not ok and "缺少必填参数" in out

    ok, out = await services.registry.call("order_query", {"order_id": "SO202611001", "x": 1})
    assert not ok and "未知参数" in out

    ok, out = await services.registry.call("order_query", {"order_id": 123})
    assert not ok and "应为字符串" in out


async def test_kb_search_tool_returns_json_hits(services):
    ok, out = await services.registry.call("kb_search", {"query": "企业版套餐多少钱"})
    assert ok
    data = json.loads(out)
    assert data["hits"]
    assert {"doc_id", "title", "snippet", "score"} <= set(data["hits"][0])


async def test_kb_search_filters_low_score(services):
    ok, out = await services.registry.call("kb_search", {"query": "火星殖民地的报销流程是什么"})
    assert ok
    data = json.loads(out)
    assert data["hits"] == []
    assert "阈值" in data["note"]


def test_order_query_found_and_missing(tmp_path):
    orders = tmp_path / "orders.json"
    orders.write_text(json.dumps([{"order_id": "SO202611001", "status": "已发货"}]), encoding="utf-8")
    tool = make_order_query_tool(str(orders))

    found = json.loads(tool.func(order_id="so202611001"))  # 大小写不敏感
    assert found["found"] is True and found["status"] == "已发货"

    missing = json.loads(tool.func(order_id="SO999999999"))
    assert missing["found"] is False


def test_ticket_create_writes_jsonl_and_validates_priority(tmp_path):
    path = tmp_path / "nested" / "tickets.jsonl"
    tool = make_ticket_create_tool(str(path))

    data = json.loads(tool.func(title="无法登录", detail="用户反馈 401", priority="high"))
    assert data["created"] is True
    assert path.exists()
    line = path.read_text(encoding="utf-8").strip()
    assert json.loads(line)["ticket_id"] == data["ticket_id"]

    with pytest.raises(ValueError):
        tool.func(title="x", detail="y", priority="urgent")

    with pytest.raises(ValueError):
        tool.func(title="  ", detail="y")


async def test_tool_exception_converted_to_error_string(tmp_path):
    reg = ToolRegistry()
    from app.tools.core import make_ticket_create_tool as mk

    reg.register(mk(str(tmp_path / "t.jsonl")))
    ok, out = await reg.call("ticket_create", {"title": "a", "detail": "b", "priority": "bad"})
    assert ok is False and "priority" in out
