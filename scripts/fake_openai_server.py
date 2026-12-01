"""本地「假 OpenAI 兼容服务」：不联网也能验证 openai 链路是否打通。

它不是玩具——用来在切真模型前，把「协议解析、工具调用、embedding 维度、分批」
这些纯工程环节先跑通。真模型挂了、没额度了、会议室没网了，都可以用它兜底演示。

启动：
    python -m scripts.fake_openai_server            # 默认 127.0.0.1:8099
    PORT=9000 python -m scripts.fake_openai_server

然后把 .env 指过来：
    OPENAI_BASE_URL=http://127.0.0.1:8099/v1
    OPENAI_API_KEY=fake
    EMBED_BASE_URL=http://127.0.0.1:8099/v1
    EMBED_MODEL=fake-bge-m3   EMBED_DIM=1024

支持的端点：POST /v1/chat/completions（含 tool_calls）、POST /v1/embeddings
"""

from __future__ import annotations

import hashlib
import os

import numpy as np
import uvicorn
from fastapi import FastAPI, Request

DIM = 1024  # 故意和 bge-m3 一致，方便验证维度校验逻辑
MODEL_EMBED = "fake-bge-m3"
MODEL_CHAT = "fake-chat"

app = FastAPI(title="fake-openai-compatible")


def _vec(text: str, dim: int = DIM) -> list[float]:
    v = np.zeros(dim, dtype=np.float32)
    for ch in text:
        h = int.from_bytes(hashlib.blake2b(ch.encode("utf-8"), digest_size=8).digest(), "big")
        v[h % dim] += 1.0 if (h >> 63) & 1 else -1.0
    n = float(np.linalg.norm(v)) or 1.0
    return (v / n).tolist()


def _chat_response(content: str, tool_calls: list[dict] | None = None) -> dict:
    message: dict = {"role": "assistant", "content": content or None}
    if tool_calls:
        message["tool_calls"] = tool_calls
    return {
        "id": "chatcmpl-fake",
        "object": "chat.completion",
        "model": MODEL_CHAT,
        "choices": [{"index": 0, "message": message, "finish_reason": "tool_calls" if tool_calls else "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 10, "total_tokens": 20},
    }


@app.post("/v1/embeddings")
async def embeddings(req: Request) -> dict:
    body = await req.json()
    raw = body.get("input", "")
    texts = [raw] if isinstance(raw, str) else list(raw)
    return {
        "object": "list",
        "model": body.get("model", MODEL_EMBED),
        "data": [{"object": "embedding", "index": i, "embedding": _vec(t)} for i, t in enumerate(texts)],
        "usage": {"prompt_tokens": sum(len(t) for t in texts), "total_tokens": sum(len(t) for t in texts)},
    }


@app.post("/v1/chat/completions")
async def chat(req: Request) -> dict:
    body = await req.json()
    messages = body.get("messages", [])
    users = [m for m in messages if m.get("role") == "user"]
    question = (users[-1]["content"] if users else "").strip()
    tool_msgs = [m for m in messages if m.get("role") == "tool"]

    if not tool_msgs:  # 第一轮：决定调工具
        return _chat_response("", [
            {
                "id": "call_fake_1",
                "type": "function",
                "function": {"name": "kb_search", "arguments": '{"query": "%s", "top_k": 4}' % question.replace('"', "'")},
            }
        ])

    # 第二轮：拿工具结果作答（这里只做「有没有内容」的演示，不做真实理解）
    snippet = (tool_msgs[-1].get("content") or "")[:160]
    return _chat_response(f"（fake 模型）根据检索结果回答：{snippet}")


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=int(os.getenv("PORT", "8099")), log_level="warning")
