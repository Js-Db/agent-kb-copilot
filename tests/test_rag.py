"""向量化与向量库测试：确定性与检索正确性。"""

from __future__ import annotations

import numpy as np
import pytest

from app.rag.chunker import Chunk
from app.rag.embedder import HashEmbedder, l2_normalize, tokenize
from app.rag.store import NumpyStore


async def test_hash_embedder_deterministic_and_normalized():
    emb = HashEmbedder(dim=128)
    a = await emb.embed(["退款政策 7 天无理由"])
    b = await emb.embed(["退款政策 7 天无理由"])
    assert a.shape == (1, 128)
    np.testing.assert_allclose(a, b)
    assert pytest.approx(float(np.linalg.norm(a[0])), abs=1e-5) == 1.0


async def test_hash_embedder_similar_text_closer_than_unrelated():
    emb = HashEmbedder(dim=256)
    vecs = await emb.embed(["退款需要扣手续费吗", "退款要收手续费", "API 调用限流 429"])
    sim_related = float(vecs[0] @ vecs[1])
    sim_unrelated = float(vecs[0] @ vecs[2])
    assert sim_related > sim_unrelated


def test_tokenize_mixes_cjk_chars_and_words():
    tokens = tokenize("API 限流 429")
    assert "api" in tokens and "429" in tokens
    assert "限" in tokens and "流" in tokens


def test_idf_downweights_common_chars():
    emb = HashEmbedder(dim=256)
    emb.fit(["退款政策", "退款规则", "计费说明", "账号权限"])
    # "退" 出现在 2 篇里，"账" 只出现在 1 篇里 -> 后者权重更高
    assert emb.idf["退"] < emb.idf["账"]
    # 语料内出现的词，权重都应低于"未登录词"上限
    assert emb.idf["退"] < emb.default_idf


def test_l2_normalize_handles_zero_row():
    mat = np.zeros((2, 3), dtype=np.float32)
    out = l2_normalize(mat)
    assert np.all(np.isfinite(out))


def _mk_chunks(n: int) -> list[Chunk]:
    return [
        Chunk(chunk_id=f"d.md#{i}", doc_id="d.md", title="D", text=f"片段{i}", order=i, meta={})
        for i in range(n)
    ]


async def test_numpy_store_search_returns_topk_sorted():
    emb = HashEmbedder(dim=64)
    texts = ["退款政策说明", "账号权限管理", "API 限流说明"]
    chunks = [
        Chunk(chunk_id=f"d.md#{i}", doc_id="d.md", title="D", text=t, order=i, meta={})
        for i, t in enumerate(texts)
    ]
    store = NumpyStore(dim=64)
    store.add(chunks, await emb.embed(texts))

    q = await emb.embed(["退款政策"])
    hits = store.search(q[0], top_k=2)
    assert len(hits) == 2
    assert hits[0][0].text == "退款政策说明"
    assert hits[0][1] >= hits[1][1]


def test_numpy_store_rejects_length_mismatch():
    store = NumpyStore(dim=4)
    with pytest.raises(ValueError):
        store.add(_mk_chunks(2), np.zeros((1, 4), dtype=np.float32))


async def test_numpy_store_save_load_roundtrip(tmp_path):
    emb = HashEmbedder(dim=32)
    chunks = _mk_chunks(3)
    store = NumpyStore(dim=32)
    store.add(chunks, await emb.embed([c.text for c in chunks]))
    store.save(tmp_path)

    restored = NumpyStore(dim=32)
    assert restored.load(tmp_path) is True
    assert len(restored) == 3
    assert restored.chunks[1].text == "片段1"


def test_numpy_store_invalid_dim_raises():
    store = NumpyStore(dim=4)
    store.add(_mk_chunks(1), np.ones((1, 4), dtype=np.float32))
    with pytest.raises(ValueError):
        store.search(np.ones(5, dtype=np.float32), top_k=1)


async def test_retriever_hits_expected_doc(services):
    hits = await services.kb.retrieve("退款要扣手续费吗", top_k=3)
    assert hits, "检索结果不应为空"
    assert hits[0].chunk.doc_id.startswith("02-售后与退款政策")
    assert hits[0].score == pytest.approx(max(h.score for h in hits))
