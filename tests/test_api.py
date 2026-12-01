"""接口层测试：HTTP 契约（状态码、字段、错误处理）。"""

from __future__ import annotations


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["chunks"] > 0
    assert body["backend"] == "numpy"


def test_root(client):
    r = client.get("/")
    assert r.status_code == 200
    assert r.json()["provider"] == "mock"


def test_chat_happy_path(client):
    r = client.post("/api/chat", json={"message": "基础版和专业版有什么区别？", "session_id": "api1"})
    assert r.status_code == 200
    body = r.json()
    assert body["answer"]
    assert body["grounded"] is True
    assert body["citations"]
    assert body["steps"] >= 2
    assert body["tool_trace"][0]["name"] == "kb_search"
    assert body["latency_ms"] >= 0


def test_chat_order_path(client):
    r = client.post("/api/chat", json={"message": "订单 SO202610018 现在什么状态", "session_id": "api2"})
    body = r.json()
    assert "已完成" in body["answer"]
    assert body["tool_trace"][0]["name"] == "order_query"


def test_chat_validation_error(client):
    assert client.post("/api/chat", json={"message": ""}).status_code == 422
    assert client.post("/api/chat", json={}).status_code == 422
    assert client.post("/api/chat", json={"message": "x" * 3000}).status_code == 422


def test_multi_turn_session(client):
    client.post("/api/chat", json={"message": "退款要手续费吗", "session_id": "sess-a"})
    r2 = client.post("/api/chat", json={"message": "那超过 30 天呢", "session_id": "sess-a"})
    assert r2.status_code == 200
    assert r2.json()["session_id"] == "sess-a"


def test_kb_reload(client):
    r = client.post("/api/kb/reload")
    assert r.status_code == 200
    body = r.json()
    assert body["documents"] >= 4
    assert body["chunks"] >= 4
    assert body["backend"] == "numpy"


def test_feedback_and_metrics(client):
    client.post("/api/chat", json={"message": "套餐多少钱"})
    r = client.post("/api/feedback", json={"message": "套餐多少钱", "verdict": "down", "comment": "答得太笼统"})
    assert r.status_code == 200 and r.json()["ok"] is True

    m = client.get("/metrics").json()
    assert m["total_requests"] >= 1
    assert m["avg_latency_ms"] >= 0
    assert m["p95_latency_ms"] >= 0


def test_openapi_schema_available(client):
    r = client.get("/openapi.json")
    assert r.status_code == 200
    paths = r.json()["paths"]
    assert "/api/chat" in paths and "/api/kb/reload" in paths
