"""集中配置：所有可调参数走环境变量 / .env，代码里不出现硬编码密钥。"""

from __future__ import annotations

from functools import lru_cache

from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# base_url 只应填到 /v1 为止，端点路径由客户端自己拼。
# 但「把完整接口地址贴进来」是最高频的配置错误（会导致 /v1/embeddings/embeddings 这种 404），
# 所以这里统一把误加的端点后缀剥掉，而不是让用户对着 404 猜。
_ENDPOINT_SUFFIXES = ("/chat/completions", "/embeddings", "/completions", "/models", "/chat")


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=".env", env_file_encoding="utf-8", extra="ignore"
    )

    @field_validator("openai_base_url", "embed_base_url", mode="after")
    @classmethod
    def _normalize_base_url(cls, value: str) -> str:
        value = (value or "").strip().rstrip("/")
        for suffix in _ENDPOINT_SUFFIXES:
            if value.endswith(suffix):
                value = value[: -len(suffix)].rstrip("/")
                break
        return value

    # --- 应用 ---
    app_name: str = "agent-kb-copilot"
    log_level: str = "INFO"

    # --- LLM ---
    llm_provider: str = "mock"          # mock | openai
    openai_base_url: str = "https://api.deepseek.com/v1"
    openai_api_key: str = ""
    llm_model: str = "deepseek-chat"
    llm_timeout_s: float = 30.0
    llm_temperature: float = 0.0        # 客服场景要稳定，默认贪心解码

    # --- 向量化 ---
    embed_provider: str = "hash"        # hash | openai
    embed_model: str = "text-embedding-3-small"
    embed_dim: int = 512                # hash 的哈希维度；openai 时当"期望维度"校验（0=不校验）
    # embedding 常常和 chat 不是同一家服务（典型：DeepSeek 只有 chat，没有 /embeddings）。
    # 留空则回退到 OPENAI_BASE_URL / OPENAI_API_KEY。
    embed_base_url: str = ""
    embed_api_key: str = ""
    embed_batch_size: int = 16          # 建索引时分批送，避免单次请求过大被限流
    embed_timeout_s: float = 60.0

    # --- 检索 / 存储 ---
    vector_backend: str = "numpy"       # numpy | chroma
    index_dir: str = "./.index"
    kb_dir: str = "./app/data/kb"

    # --- 编排 ---
    top_k: int = 4
    max_steps: int = 5                  # Agent 最大思考-行动轮数，防死循环
    session_max_turns: int = 6          # 会话记忆窗口（最近 N 轮）
    # 检索置信度门槛：低于此分的片段视为"无关"直接丢弃；丢弃后没有依据 -> 转人工。
    # 注意：这个值跟向量模型强相关，换 embedding 模型后必须重新标定（见 docs/04-迭代日志）
    min_score: float = 0.16
    # 混合打分里"关键词覆盖率"的权重。hash 词面向量靠它补语义；换成真语义向量后
    # 字面匹配反而会拖偏排序，建议降到 0.03 或直接 0（见 docs/05-切换真实模型）。
    lexical_weight: float = 0.15

    # --- 数据文件 ---
    orders_file: str = "./app/data/orders.json"
    tickets_file: str = "./app/data/tickets.jsonl"
    feedback_file: str = "./data/feedback.jsonl"   # 用户反馈落盘位置（测试里指到临时目录）


@lru_cache
def get_settings() -> Settings:
    return Settings()
