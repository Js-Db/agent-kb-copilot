"""向量化（embedding）：把文本变成向量，才能算"语义相似度"。

两种实现：
1. HashEmbedder —— 离线确定性向量：中文按字符、英文按词切分，哈希到固定维度，
   并用 TF-IDF 加权（语料内统计 IDF）。它不"懂"语义，但零依赖、结果可复现，
   用来把整条链路先跑通、写测试，同时也是理解"向量检索到底在算什么"的最佳样本。
2. OpenAICompatEmbedder —— 走标准 /v1/embeddings 接口（OpenAI / 智谱 / bge-m3 服务器均可）。

生产环境换成 2，其余代码一行不用改 —— 这就是"面向接口编程"的价值。
"""

from __future__ import annotations

import hashlib
import math
import re
from collections import Counter
from typing import Any, Protocol

import httpx
import numpy as np

_CJK = re.compile(r"[\u4e00-\u9fff]")
_WORD = re.compile(r"[a-zA-Z0-9]+")


def tokenize(text: str) -> list[str]:
    """中文字符 + 英文/数字词。字符级切分简单、不会切错词，配合 TF-IDF 足够做召回基线。"""
    text = text.lower()
    return _WORD.findall(text) + _CJK.findall(text)


def l2_normalize(mat: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return mat / norms


def _hash_slot(token: str, dim: int) -> tuple[int, float]:
    digest = hashlib.blake2b(token.encode("utf-8"), digest_size=8).digest()
    h = int.from_bytes(digest, "big")
    return h % dim, (1.0 if (h >> 63) & 1 else -1.0)


class Embedder(Protocol):
    dim: int
    name: str

    async def embed(self, texts: list[str]) -> np.ndarray: ...


class HashEmbedder:
    """哈希 + TF-IDF 向量器。维度固定，词表不占内存，适合做离线基线。"""

    name = "hash"

    def __init__(self, dim: int = 512) -> None:
        if dim <= 0:
            raise ValueError("dim 必须为正数")
        self.dim = dim
        self.idf: dict[str, float] = {}
        self.default_idf = 1.0

    # ---------- 语料统计：IDF 让"的/是/在"这类高频字失去权重 ----------
    def fit(self, texts: list[str]) -> None:
        n = len(texts)
        if n == 0:
            return
        df: Counter[str] = Counter()
        for t in texts:
            df.update(set(tokenize(t)))
        self.idf = {tok: math.log((n + 1) / (cnt + 1)) + 1.0 for tok, cnt in df.items()}
        # 未登录词给最高权重：它与任何文档都不重合，只会稀释查询向量，从而压低整体相似度
        self.default_idf = math.log(n + 1) + 1.0

    def state(self) -> dict[str, Any]:
        return {"dim": self.dim, "idf": self.idf, "default_idf": self.default_idf}

    def load_state(self, state: dict[str, Any]) -> None:
        self.dim = int(state.get("dim", self.dim))
        self.idf = {k: float(v) for k, v in (state.get("idf") or {}).items()}
        self.default_idf = float(state.get("default_idf", 1.0))

    # ---------- 向量化 ----------
    def _one(self, text: str) -> np.ndarray:
        vec = np.zeros(self.dim, dtype=np.float32)
        counts = Counter(tokenize(text))
        for tok, cnt in counts.items():
            idx, sign = _hash_slot(tok, self.dim)
            weight = (1.0 + math.log(cnt)) * self.idf.get(tok, self.default_idf)
            vec[idx] += sign * weight
        return vec

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, self.dim), dtype=np.float32)
        return l2_normalize(np.vstack([self._one(t) for t in texts]))


class OpenAICompatEmbedder:
    """标准 /embeddings 客户端。国内主流服务（OpenAI、智谱、硅基流动、Ollama、Xinference）都兼容。

    三个必须处理好的工程细节：
    1. 分批：一次送几百条会被限流或超时，按 EMBED_BATCH_SIZE 切开；
    2. 维度：不同模型维度不同（bge-m3=1024、text-embedding-3-small=1536），
       和索引不一致就必须重建，这里做一次显式校验把话说清楚；
    3. 错误：把服务返回的 body 带出来，否则 401/404 只会看到一句无用的 "Client error"。
    """

    name = "openai"

    def __init__(
        self,
        base_url: str,
        api_key: str,
        model: str,
        timeout_s: float = 60.0,
        batch_size: int = 16,
        expected_dim: int = 0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.timeout_s = timeout_s
        self.batch_size = max(1, batch_size)
        self.expected_dim = max(0, expected_dim)
        self.transport = transport
        self.dim = self.expected_dim  # 已知则由配置给定，否则首次调用后确定

    async def _embed_batch(self, client: httpx.AsyncClient, texts: list[str]) -> np.ndarray:
        resp = await client.post(
            f"{self.base_url}/embeddings",
            headers={"Authorization": f"Bearer {self.api_key}"},
            json={"model": self.model, "input": texts},
        )
        if resp.status_code >= 400:
            raise RuntimeError(
                f"embedding 服务返回 {resp.status_code}：{resp.text[:300]}。"
                f"请检查 EMBED_BASE_URL（当前 {self.base_url}）、EMBED_MODEL（当前 {self.model}）"
                f"与服务是否提供 /embeddings 接口。"
            )
        payload = resp.json()
        rows = payload.get("data")
        if not isinstance(rows, list) or len(rows) != len(texts):
            raise RuntimeError(f"embedding 返回条数不符：期望 {len(texts)}，实际 {len(rows or [])}")
        # 有些服务不保证顺序，按 index 回排
        rows = sorted(rows, key=lambda d: d.get("index", 0))
        return np.array([d["embedding"] for d in rows], dtype=np.float32)

    async def embed(self, texts: list[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, max(self.dim, 1)), dtype=np.float32)

        parts: list[np.ndarray] = []
        async with httpx.AsyncClient(timeout=self.timeout_s, transport=self.transport) as client:
            for i in range(0, len(texts), self.batch_size):
                parts.append(await self._embed_batch(client, texts[i : i + self.batch_size]))
        mat = np.vstack(parts)

        if self.dim and mat.shape[1] != self.dim:
            raise RuntimeError(
                f"embedding 维度不一致：期望 {self.dim} 维，模型 {self.model} 实际返回 {mat.shape[1]} 维。\n"
                f"处理办法：把 EMBED_DIM 改成 {mat.shape[1]}（想关闭校验就填 0），"
                f"然后重建索引：python -m scripts.ingest --rebuild"
            )
        self.dim = mat.shape[1]
        return l2_normalize(mat)


def build_embedder(
    provider: str,
    *,
    dim: int,
    base_url: str,
    api_key: str,
    model: str,
    timeout_s: float,
    batch_size: int = 16,
    transport: httpx.AsyncBaseTransport | None = None,
) -> Embedder:
    if provider == "hash":
        return HashEmbedder(dim=dim)
    if provider == "openai":
        return OpenAICompatEmbedder(
            base_url, api_key, model, timeout_s,
            batch_size=batch_size, expected_dim=dim, transport=transport,
        )
    raise ValueError(f"未知的 embed_provider: {provider}（可选 hash / openai）")


def build_embedder_from_settings(settings, *, transport: httpx.AsyncBaseTransport | None = None) -> Embedder:
    """从 Settings 造向量化器。services / ingest / eval 三处共用，避免改配置时漏改。"""
    return build_embedder(
        settings.embed_provider,
        dim=settings.embed_dim,
        base_url=(settings.embed_base_url or settings.openai_base_url),
        api_key=(settings.embed_api_key or settings.openai_api_key),
        model=settings.embed_model,
        timeout_s=settings.embed_timeout_s,
        batch_size=settings.embed_batch_size,
        transport=transport,
    )
