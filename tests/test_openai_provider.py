"""openai 兼容链路的测试：不联网，用 httpx.MockTransport 模拟服务端。

覆盖切真模型时最容易出问题的四件事：分批、维度、乱序返回、错误信息。
"""

from __future__ import annotations

import json

import httpx
import pytest

from app.llm.base import LLMError
from app.llm.openai_compat import OpenAICompatClient
from app.rag.embedder import OpenAICompatEmbedder


def embed_handler(calls: list[dict], dim: int = 64, shuffle: bool = False):
    """返回 one-hot 向量：第 i 条文本的第 i 位为 1，方便断言"顺序有没有错"。"""

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        calls.append(body)
        texts = body["input"]
        rows = [
            {"index": i, "embedding": [1.0 if j == i else 0.0 for j in range(dim)]}
            for i in range(len(texts))
        ]
        if shuffle:
            rows = list(reversed(rows))
        return httpx.Response(200, json={"data": rows, "model": body.get("model")})

    return handler


async def test_embedder_splits_batches():
    calls: list[dict] = []
    emb = OpenAICompatEmbedder(
        "http://fake/v1", "k", "m", batch_size=10, transport=httpx.MockTransport(embed_handler(calls))
    )
    mat = await emb.embed([f"text-{i}" for i in range(31)])
    assert mat.shape == (31, 64)
    assert [len(c["input"]) for c in calls] == [10, 10, 10, 1]
    assert emb.dim == 64
    # 已做 L2 归一化：one-hot 归一化后仍是 one-hot
    assert abs(float((mat[0] ** 2).sum()) - 1.0) < 1e-5


async def test_embedder_reorders_by_index():
    emb = OpenAICompatEmbedder(
        "http://fake/v1", "k", "m", batch_size=10,
        transport=httpx.MockTransport(embed_handler([], dim=8, shuffle=True)),
    )
    mat = await emb.embed(["a", "b", "c"])
    # 服务端倒序返回；客户端按 index 排回后，第 k 条应在第 k 位为 1
    assert [int(row.argmax()) for row in mat] == [0, 1, 2]


async def test_embedder_dim_mismatch_raises_with_fix_hint():
    emb = OpenAICompatEmbedder(
        "http://fake/v1", "k", "bge-m3", expected_dim=1024,
        transport=httpx.MockTransport(embed_handler([], dim=8)),
    )
    with pytest.raises(RuntimeError) as exc:
        await emb.embed(["x"])
    msg = str(exc.value)
    assert "EMBED_DIM" in msg and "1024" in msg and "rebuild" in msg


async def test_embedder_http_error_includes_endpoint_hint():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(404, text='{"error":"no such route"}')

    emb = OpenAICompatEmbedder("http://fake/v1", "k", "m", transport=httpx.MockTransport(handler))
    with pytest.raises(RuntimeError) as exc:
        await emb.embed(["x"])
    msg = str(exc.value)
    assert "404" in msg and "EMBED_BASE_URL" in msg and "/embeddings" in msg


def chat_handler(payload: dict):
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json=payload)

    return handler


async def test_chat_parses_tool_calls():
    payload = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": None,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "kb_search", "arguments": '{"query": "退款"}'},
                }],
            },
            "finish_reason": "tool_calls",
        }],
        "usage": {"prompt_tokens": 12, "completion_tokens": 3},
    }
    client = OpenAICompatClient("http://fake/v1", "k", "m", transport=httpx.MockTransport(chat_handler(payload)))
    resp = await client.chat([{"role": "user", "content": "退款"}], tools=[{"type": "function"}])
    assert resp.wants_tool is True
    assert resp.tool_calls[0].name == "kb_search"
    assert resp.tool_calls[0].arguments == {"query": "退款"}
    assert resp.usage["prompt_tokens"] == 12


async def test_chat_bad_json_arguments_does_not_crash():
    payload = {
        "choices": [{
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"id": "c1", "function": {"name": "kb_search", "arguments": "{oops"}}],
            }
        }]
    }
    client = OpenAICompatClient("http://fake/v1", "k", "m", transport=httpx.MockTransport(chat_handler(payload)))
    resp = await client.chat([{"role": "user", "content": "x"}])
    assert resp.tool_calls[0].arguments.get("__raw__") == "{oops"


async def test_chat_http_error_becomes_llm_error():
    def handler(_: httpx.Request) -> httpx.Response:
        return httpx.Response(401, text="invalid api key")

    client = OpenAICompatClient("http://fake/v1", "bad", "m", transport=httpx.MockTransport(handler))
    with pytest.raises(LLMError) as exc:
        await client.chat([{"role": "user", "content": "x"}])
    assert "401" in str(exc.value)


async def test_index_meta_mismatch_blocks_load(tmp_path):
    """换了向量器但没重建索引 —— 启动时就要拦住，而不是等检索报维度错。"""
    from app.rag.chunker import chunk_documents
    from app.rag.embedder import HashEmbedder
    from app.rag.loader import Document
    from app.rag.retriever import KnowledgeBase
    from app.rag.store import NumpyStore

    emb = HashEmbedder(dim=32)
    store = NumpyStore(dim=32)
    chunks = chunk_documents([Document(doc_id="a.md", title="A", text="退款规则说明" * 30)])
    store.add(chunks, await emb.embed([c.text for c in chunks]))
    store.save(tmp_path, extra={"embedder": "openai", "model": "bge-m3"})

    kb = KnowledgeBase(HashEmbedder(dim=32), NumpyStore(dim=32), tmp_path)
    with pytest.raises(RuntimeError) as exc:
        kb.load_index()
    assert "重建索引" in str(exc.value)


async def test_index_meta_mismatch_blocks_load(tmp_path):
    """换了向量器但没重建索引 —— 启动时就要拦住，而不是等检索报维度错。"""
    from app.rag.chunker import chunk_documents
    from app.rag.embedder import HashEmbedder
    from app.rag.loader import Document
    from app.rag.retriever import KnowledgeBase
    from app.rag.store import NumpyStore

    emb = HashEmbedder(dim=32)
    store = NumpyStore(dim=32)
    chunks = chunk_documents([Document(doc_id="a.md", title="A", text="退款规则说明" * 30)])
    store.add(chunks, await emb.embed([c.text for c in chunks]))
    store.save(tmp_path, extra={"embedder": "openai", "model": "bge-m3"})

    kb = KnowledgeBase(HashEmbedder(dim=32), NumpyStore(dim=32), tmp_path)
    with pytest.raises(RuntimeError) as exc:
        kb.load_index()
    assert "重建索引" in str(exc.value)
