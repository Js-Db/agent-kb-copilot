"""工具注册表：Agent 能"动手做事"的关键。

设计要点（面试常被追问）：
1. 工具描述（description）不是给人看的注释，是给大模型看的"说明书"，决定它选哪个工具；
2. 参数用 JSON Schema 声明，模型按 schema 生成调用参数，服务端再做校验；
3. 工具内部异常必须转成字符串结果返回给模型，而不是直接抛 500 —— 让 Agent 有机会自我修复。
"""

from __future__ import annotations

import inspect
import json
from dataclasses import dataclass, field
from typing import Any, Callable

MAX_OUTPUT_CHARS = 4000


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]
    func: Callable[..., Any]
    required: list[str] = field(default_factory=list)

    def spec(self) -> dict[str, Any]:
        """转成 OpenAI tools 参数格式（各家兼容接口都认这个结构）。"""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": {
                    "type": "object",
                    "properties": self.parameters,
                    "required": self.required,
                },
            },
        }


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        if tool.name in self._tools:
            raise ValueError(f"工具重名：{tool.name}")
        self._tools[tool.name] = tool

    def names(self) -> list[str]:
        return list(self._tools)

    def specs(self) -> list[dict[str, Any]]:
        return [t.spec() for t in self._tools.values()]

    def get(self, name: str) -> Tool | None:
        return self._tools.get(name)

    def _validate(self, tool: Tool, args: dict[str, Any]) -> None:
        missing = [k for k in tool.required if k not in args]
        if missing:
            raise ValueError(f"缺少必填参数：{','.join(missing)}")
        for k, v in args.items():
            if k not in tool.parameters:
                raise ValueError(f"未知参数：{k}")
            expect = tool.parameters[k].get("type")
            if expect == "integer" and not isinstance(v, int):
                raise ValueError(f"参数 {k} 应为整数")
            if expect == "string" and not isinstance(v, str):
                raise ValueError(f"参数 {k} 应为字符串")

    async def call(self, name: str, args: dict[str, Any] | None = None) -> tuple[bool, str]:
        """执行工具，返回 (是否成功, 文本结果)。永不抛异常给上层。

        同步/异步工具都能接：检索类走 async，本地文件类走 sync。
        """
        tool = self._tools.get(name)
        if tool is None:
            return False, f"ERROR: 不存在的工具 {name}，可用工具：{', '.join(self._tools)}"
        args = args or {}
        try:
            self._validate(tool, args)
            out = tool.func(**args)
            if inspect.isawaitable(out):
                out = await out
            if not isinstance(out, str):
                out = json.dumps(out, ensure_ascii=False)
            return True, out[:MAX_OUTPUT_CHARS]
        except Exception as exc:  # noqa: BLE001 - 工具异常必须可被 Agent 感知
            return False, f"ERROR: 调用 {name} 失败：{type(exc).__name__}: {exc}"
