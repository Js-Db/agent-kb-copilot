"""LLM 抽象层：Agent 只依赖这个协议，不关心背后是 Ollama、vLLM 还是 DeepSeek。

这是本项目最重要的架构决策之一。面试被问"如果要换模型怎么办"，答案是：
改一个环境变量，不动业务代码。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Protocol


class LLMError(RuntimeError):
    """模型调用失败（超时、鉴权、限流、返回格式异常）统一收敛到这里。"""


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any] = field(default_factory=dict)


@dataclass
class LLMResponse:
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    usage: dict[str, int] = field(default_factory=dict)

    @property
    def wants_tool(self) -> bool:
        return bool(self.tool_calls)


class LLMClient(Protocol):
    provider: str

    async def chat(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        temperature: float = 0.0,
    ) -> LLMResponse: ...
