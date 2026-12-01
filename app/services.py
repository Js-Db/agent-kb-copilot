"""服务装配：把所有零件在这里组装好，接口层只依赖这个容器。

顺序：配置 → 向量化器 → 向量库 → 知识库(检索) → 工具注册表 → 模型 → Agent 运行时
这是"依赖倒置"的落点：底层实现可替换，装配处只认接口。
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from pathlib import Path

from .agent.loop import AgentRuntime
from .agent.memory import SessionMemory
from .config import Settings, get_settings
from .llm.base import LLMClient
from .llm import build_llm
from .metrics import Metrics
from .rag.embedder import Embedder, build_embedder_from_settings
from .rag.retriever import KnowledgeBase
from .rag.store import build_store
from .tools.core import build_registry
from .tools.registry import ToolRegistry


@dataclass
class Services:
    settings: Settings
    embedder: Embedder
    kb: KnowledgeBase
    registry: ToolRegistry
    llm: LLMClient
    memory: SessionMemory
    agent: AgentRuntime
    metrics: Metrics = field(default_factory=Metrics)

    @property
    def chunks(self) -> int:
        return self.kb.size


def build_services(settings: Settings | None = None, *, rebuild: bool = False) -> Services:
    """同步入口：给测试、CLI 脚本用。服务里涉及异步（向量化/建索引），这里开一个事件循环跑完。"""
    return asyncio.run(build_services_async(settings, rebuild=rebuild))


async def build_services_async(settings: Settings | None = None, *, rebuild: bool = False) -> Services:
    """异步入口：给 FastAPI 启动钩子用（此时已经有事件循环，不能再 asyncio.run）。"""
    settings = settings or get_settings()

    embedder = build_embedder_from_settings(settings)
    store = build_store(settings.vector_backend, settings.embed_dim or 1, settings.index_dir)
    kb = KnowledgeBase(
        embedder, store, settings.index_dir, lexical_weight=settings.lexical_weight
    )

    if rebuild or not kb.load_index() or kb.size == 0:
        if not Path(settings.kb_dir).exists():
            raise RuntimeError(f"知识库目录不存在：{settings.kb_dir}")
        await kb.build(settings.kb_dir)

    registry = build_registry(
        kb,
        orders_file=settings.orders_file,
        tickets_file=settings.tickets_file,
        top_k=settings.top_k,
        min_score=settings.min_score,
    )
    llm = build_llm(settings)
    memory = SessionMemory(max_turns=settings.session_max_turns)
    agent = AgentRuntime(llm=llm, registry=registry, memory=memory, settings=settings)

    return Services(
        settings=settings,
        embedder=embedder,
        kb=kb,
        registry=registry,
        llm=llm,
        memory=memory,
        agent=agent,
    )
