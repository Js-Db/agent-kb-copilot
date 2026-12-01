"""压力测试：并发 40 个请求打同一个 Agent 接口。

注意这是"进程内压测"（ASGITransport 不经过真实网络），用来验证：
1. 有没有共享状态被并发写坏（比如索引、会话字典）；
2. 延迟分布是否可接受（P95）。
真实环境压测请用 scripts/load_test.py 打 http://localhost:8000。
"""

from __future__ import annotations

import asyncio
import statistics
import time

import httpx
import pytest

from app.main import create_app

CONCURRENCY = 40
QUESTIONS = [
    "专业版一年多少钱",
    "退款要扣手续费吗",
    "成员上限是多少人",
    "API 报 429 怎么处理",
    "订单 SO202611001 什么时候到",
    "我要投诉，转人工",
]


@pytest.mark.asyncio
async def test_concurrent_chat_requests(services):
    app = create_app(services.settings, services=services)
    transport = httpx.ASGITransport(app=app)

    latencies: list[float] = []
    statuses: list[int] = []

    async with httpx.AsyncClient(transport=transport, base_url="http://test", timeout=30) as client:
        async def one(i: int) -> None:
            t0 = time.perf_counter()
            r = await client.post(
                "/api/chat",
                json={"message": QUESTIONS[i % len(QUESTIONS)], "session_id": f"load-{i}"},
            )
            latencies.append((time.perf_counter() - t0) * 1000)
            statuses.append(r.status_code)

        await asyncio.gather(*(one(i) for i in range(CONCURRENCY)))

    assert len(statuses) == CONCURRENCY
    assert set(statuses) == {200}, f"存在非 200 响应：{statuses}"

    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    print(
        f"\n[压测] 并发={CONCURRENCY} 平均={statistics.mean(latencies):.1f}ms "
        f"P95={p95:.1f}ms 最大={max(latencies):.1f}ms"
    )
    # mock 模型无网络 IO，应远低于 200ms；真实模型受上游限流影响，此处只保证不雪崩
    assert p95 < 2000

    metrics = (await client.get("/metrics")).json() if False else app.state.services.metrics.snapshot()
    assert metrics["total_requests"] >= CONCURRENCY
    assert metrics["total_errors"] == 0
