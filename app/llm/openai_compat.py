"""OpenAI 兼容协议的客户端：一套代码对接 Ollama / vLLM / DeepSeek / 智谱 / OneAPI。

选它的理由（面试可讲）：
- 国内几乎所有模型服务都提供 OpenAI 兼容端点，换模型只改 base_url + model 名；
- 请求/响应结构标准化，function calling（工具调用）字段统一；
- 本地 Ollama 也能用同一套代码，私有化部署不用重写。
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

from .base import LLMClient, LLMError, LLMResponse, ToolCall


class OpenAICompatClient(LLMClient):
    provider = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 30.0,
        max_retries: int = 1,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.transport = transport  # 测试或走代理时注入，生产留 None

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse:
        payload: dict[str, Any] = {
            "model": self.model,
            "messages": messages,
            "temperature": temperature,
        }
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        last_err: Exception | None = None
        for attempt in range(self.max_retries + 1):
            try:
                async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
                    resp = await client.post(
                        f"{self.base_url}/chat/completions",
                        headers={
                            "Authorization": f"Bearer {self.api_key}",
                            "Content-Type": "application/json",
                        },
                        json=payload,
                    )
                if resp.status_code >= 400:
                    raise LLMError(f"模型服务返回 {resp.status_code}: {resp.text[:300]}")
                return self._parse(resp.json())
            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_err = exc
                if attempt < self.max_retries:
                    await asyncio.sleep(0.4 * (attempt + 1))
                    continue
                raise LLMError(f"模型服务连接失败：{exc}") from exc
        raise LLMError(f"模型调用失败：{last_err}")

    @staticmethod
    def _parse(data: dict[str, Any]) -> LLMResponse:
        try:
            choice = data["choices"][0]["message"]
        except (KeyError, IndexError) as exc:
            raise LLMError(f"模型返回结构异常：{str(data)[:300]}") from exc

        calls: list[ToolCall] = []
        for i, tc in enumerate(choice.get("tool_calls") or []):
            fn = tc.get("function") or {}
            raw_args = fn.get("arguments") or "{}"
            try:
                args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
            except json.JSONDecodeError:
                # 模型偶尔输出非法 JSON：记原始串，交给工具层报错，不断链
                args = {"__raw__": raw_args}
            calls.append(ToolCall(id=tc.get("id") or f"call_{i}", name=fn.get("name", ""), arguments=args))

        usage = data.get("usage") or {}
        return LLMResponse(
            content=choice.get("content") or "",
            tool_calls=calls,
            usage={
                "prompt_tokens": int(usage.get("prompt_tokens", 0)),
                "completion_tokens": int(usage.get("completion_tokens", 0)),
            },
        )
