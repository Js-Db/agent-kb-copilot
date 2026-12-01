"""极简运行指标：不引入 Prometheus，先把"平均延迟 / P95 / 转人工率"讲清楚。

面试延伸：生产上换 prometheus_client 暴露 /metrics，或接 OpenTelemetry，
但指标口径（哪些算失败、P95 怎么算）是同一套。
"""

from __future__ import annotations

import threading


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.total_requests = 0
        self.total_errors = 0
        self.human_handover = 0
        self._latencies: list[float] = []

    def record(self, latency_ms: float, *, error: bool = False, needs_human: bool = False) -> None:
        with self._lock:
            self.total_requests += 1
            if error:
                self.total_errors += 1
            if needs_human:
                self.human_handover += 1
            self._latencies.append(latency_ms)
            if len(self._latencies) > 2000:  # 控制内存，只留最近 2000 条
                del self._latencies[: len(self._latencies) - 2000]

    @staticmethod
    def _pct(values: list[float], p: float) -> float:
        if not values:
            return 0.0
        ordered = sorted(values)
        idx = min(len(ordered) - 1, max(0, int(round((p / 100) * (len(ordered) - 1)))))
        return round(ordered[idx], 2)

    def snapshot(self) -> dict:
        with self._lock:
            lat = list(self._latencies)
            return {
                "total_requests": self.total_requests,
                "total_errors": self.total_errors,
                "avg_latency_ms": round(sum(lat) / len(lat), 2) if lat else 0.0,
                "p95_latency_ms": self._pct(lat, 95),
                "human_handover": self.human_handover,
            }
