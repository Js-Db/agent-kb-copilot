"""FastAPI 入口：把 Agent 暴露成 HTTP 接口。

这一层只做四件事，业务逻辑一行都不写：
1. 参数校验（Pydantic 自动完成，非法请求直接 422）
2. 调用 Agent
3. 结构化成响应（附引用、工具轨迹、耗时，便于前端展示"思考过程"）
4. 记录指标 / 错误兜底

启动方式（--factory 表示由 uvicorn 调工厂函数，而不是找模块级 app 变量）：
    uvicorn app.main:create_app --factory --reload
"""

from __future__ import annotations

import json
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware

from . import __version__
from .config import Settings, get_settings
from .schemas import (
    ChatRequest,
    ChatResponse,
    Citation,
    FeedbackRequest,
    HealthResponse,
    IngestResponse,
    MetricsResponse,
    ToolCallRecord,
)
from .services import Services, build_services_async

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
logger = logging.getLogger("agent")


def create_app(settings: Settings | None = None, *, services: Services | None = None) -> FastAPI:
    settings = settings or get_settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # 索引在启动时构建/加载，不阻塞 worker 之外的请求；导入模块时不产生任何副作用
        if app.state.services is None:
            logger.info("正在初始化服务：provider=%s", settings.llm_provider)
            app.state.services = await build_services_async(settings)
            logger.info("初始化完成：chunks=%d", app.state.services.chunks)
        yield

    app = FastAPI(
        title="云枢知识库客服智能体",
        version=__version__,
        description="RAG 检索 + 工具调用 + 任务编排的最小可用实现",
        lifespan=lifespan,
    )
    app.state.services = services
    app.state.settings = settings
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )

    def svc(request: Request) -> Services:
        return request.app.state.services

    @app.get("/", tags=["meta"])
    def root(request: Request) -> dict:
        s = svc(request)
        return {
            "name": settings.app_name,
            "version": __version__,
            "provider": s.llm.provider,
            "docs": "/docs",
        }

    @app.get("/health", response_model=HealthResponse, tags=["meta"])
    def health(request: Request) -> HealthResponse:
        s = svc(request)
        return HealthResponse(
            status="ok",
            provider=s.llm.provider,
            backend=s.kb.store.backend,
            chunks=s.chunks,
            version=__version__,
        )

    @app.post("/api/chat", response_model=ChatResponse, tags=["agent"])
    async def chat(req: ChatRequest, request: Request) -> ChatResponse:
        s = svc(request)
        try:
            result = await s.agent.run(req.message, session_id=req.session_id)
        except Exception as exc:  # noqa: BLE001 - 对外统一 500，对内保留堆栈
            s.metrics.record(0.0, error=True)
            logger.exception("chat failed: %s", exc)
            raise HTTPException(status_code=500, detail="智能体处理失败，请稍后重试") from exc

        s.metrics.record(result.latency_ms, needs_human=result.needs_human)
        logger.info(
            "chat session=%s steps=%d latency=%.1fms grounded=%s human=%s",
            req.session_id, result.steps, result.latency_ms, result.grounded, result.needs_human,
        )
        return ChatResponse(
            answer=result.answer,
            citations=[Citation(**c) for c in result.citations],
            tool_trace=[
                ToolCallRecord(
                    name=t["name"],
                    args=t.get("args", {}),
                    ok=t.get("ok", False),
                    latency_ms=t.get("latency_ms", 0.0),
                    output_preview=t.get("output_preview", ""),
                )
                for t in result.tool_trace
            ],
            grounded=result.grounded,
            needs_human=result.needs_human,
            steps=result.steps,
            latency_ms=result.latency_ms,
            provider=result.provider,
            session_id=req.session_id,
        )

    @app.post("/api/kb/reload", response_model=IngestResponse, tags=["knowledge"])
    async def reload_kb(request: Request) -> IngestResponse:
        s = svc(request)
        stats = await s.kb.build(s.settings.kb_dir)
        logger.info("kb reloaded docs=%d chunks=%d", stats["documents"], stats["chunks"])
        return IngestResponse(
            documents=stats["documents"],
            chunks=stats["chunks"],
            backend=stats["backend"],
            index_dir=str(Path(s.settings.index_dir).resolve()),
        )

    @app.post("/api/feedback", tags=["agent"])
    def feedback(req: FeedbackRequest, request: Request) -> dict:
        # 路径走配置，别硬编码：否则跑一次测试就会在项目根目录留下 data/
        path = Path(request.app.state.settings.feedback_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {"ts": time.strftime("%Y-%m-%d %H:%M:%S"), **req.model_dump()}
        with path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
        return {"ok": True, "stored": str(path.resolve())}

    @app.get("/metrics", response_model=MetricsResponse, tags=["meta"])
    def metrics(request: Request) -> MetricsResponse:
        return MetricsResponse(**svc(request).metrics.snapshot())

    # 演示用前端：零构建的静态页，面试现场直接打开 /ui 就能点
    static_dir = Path(__file__).parent / "static"
    if static_dir.exists():
        from fastapi.staticfiles import StaticFiles

        app.mount("/ui", StaticFiles(directory=static_dir, html=True), name="ui")

    return app


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run("app.main:create_app", factory=True, host="0.0.0.0", port=8000)
