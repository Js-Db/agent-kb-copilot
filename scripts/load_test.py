"""接口压测（打真实 HTTP 服务）。

用法：
    # 1. 先起服务
    uvicorn app.main:create_app --factory --port 8000
    # 2. 再压测
    python -m scripts.load_test --url http://127.0.0.1:8000 -n 200 -c 20

看三个数就够：成功率、P95 延迟、吞吐。P95 是面试里最常被问的指标口径。
"""

from __future__ import annotations

import argparse
import asyncio
import statistics
import time

import httpx

QUESTIONS = [
    "专业版一年多少钱",
    "退款要扣手续费吗",
    "成员上限是多少人",
    "API 报 429 怎么处理",
    "帮我查订单 SO202611001 的物流",
    "我要投诉，转人工",
    "数据同步延迟怎么办",
    "支持企业微信登录吗",
]


async def one(client: httpx.AsyncClient, i: int, url: str) -> tuple[int, float]:
    t0 = time.perf_counter()
    r = await client.post(
        f"{url}/api/chat",
        json={"message": QUESTIONS[i % len(QUESTIONS)], "session_id": f"load-{i}"},
    )
    return r.status_code, (time.perf_counter() - t0) * 1000


async def main(url: str, n: int, concurrency: int) -> None:
    sem = asyncio.Semaphore(concurrency)
    results: list[tuple[int, float]] = []
    started = time.perf_counter()

    async with httpx.AsyncClient(timeout=60) as client:
        async def task(i: int) -> None:
            async with sem:
                results.append(await one(client, i, url))

        await asyncio.gather(*(task(i) for i in range(n)))

    cost = time.perf_counter() - started
    lat = sorted(ms for _, ms in results)
    ok = sum(1 for code, _ in results if code == 200)

    def pct(p: float) -> float:
        return lat[min(len(lat) - 1, int(p / 100 * (len(lat) - 1)))]

    print(f"请求 {n} · 并发 {concurrency} · 总耗时 {cost:.2f}s · 吞吐 {n / cost:.1f} req/s")
    print(f"成功率 {ok / n:.1%}  平均 {statistics.mean(lat):.1f}ms  "
          f"P50 {pct(50):.1f}ms  P95 {pct(95):.1f}ms  最大 {max(lat):.1f}ms")
    failures = [c for c, _ in results if c != 200]
    if failures:
        from collections import Counter

        print("失败状态码分布：", dict(Counter(failures)))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Agent 接口压测")
    ap.add_argument("--url", default="http://127.0.0.1:8000")
    ap.add_argument("-n", "--requests", type=int, default=100)
    ap.add_argument("-c", "--concurrency", type=int, default=10)
    a = ap.parse_args()
    asyncio.run(main(a.url, a.requests, a.concurrency))
