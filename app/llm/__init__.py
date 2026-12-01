"""模型工厂：按配置返回具体客户端，上层只拿到 LLMClient 协议。"""

from __future__ import annotations

from ..config import Settings
from .base import LLMClient, LLMError, LLMResponse, ToolCall
from .mock import MockLLM
from .openai_compat import OpenAICompatClient


def build_llm(settings: Settings | None = None, **overrides) -> LLMClient:
    if settings is None:
        from ..config import get_settings

        settings = get_settings()

    provider = overrides.get("provider", settings.llm_provider)
    if provider == "mock":
        return MockLLM(latency_ms=float(overrides.get("latency_ms", 0.0)))
    if provider == "openai":
        return OpenAICompatClient(
            base_url=overrides.get("base_url", settings.openai_base_url),
            api_key=overrides.get("api_key", settings.openai_api_key),
            model=overrides.get("model", settings.llm_model),
            timeout_s=overrides.get("timeout_s", settings.llm_timeout_s),
        )
    raise LLMError(f"未知的 llm_provider: {provider}（可选 mock / openai）")


__all__ = ["LLMClient", "LLMError", "LLMResponse", "ToolCall", "MockLLM", "OpenAICompatClient", "build_llm"]
