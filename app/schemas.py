"""接口层数据结构：请求与响应都强类型化，接口文档自动生成。"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field


class ChatRequest(BaseModel):
    message: str = Field(..., min_length=1, max_length=2000, description="用户问题")
    session_id: str = Field("default", max_length=64, description="会话 ID，用于多轮记忆")


class Citation(BaseModel):
    doc_id: str
    title: str
    snippet: str
    score: float


class ToolCallRecord(BaseModel):
    name: str
    args: dict[str, Any] = Field(default_factory=dict)
    ok: bool
    latency_ms: float
    output_preview: str = ""


class ChatResponse(BaseModel):
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    tool_trace: list[ToolCallRecord] = Field(default_factory=list)
    grounded: bool = Field(False, description="回答是否有知识库/工具依据")
    needs_human: bool = Field(False, description="是否建议转人工")
    steps: int = 0
    latency_ms: float = 0.0
    provider: str = ""
    session_id: str = ""


class FeedbackRequest(BaseModel):
    session_id: str = "default"
    message: str = ""
    answer: str = ""
    verdict: Literal["up", "down"] = "up"
    comment: str = ""


class IngestResponse(BaseModel):
    documents: int
    chunks: int
    backend: str
    index_dir: str


class HealthResponse(BaseModel):
    status: str
    provider: str
    backend: str
    chunks: int
    version: str


class MetricsResponse(BaseModel):
    total_requests: int
    total_errors: int
    avg_latency_ms: float
    p95_latency_ms: float
    human_handover: int
