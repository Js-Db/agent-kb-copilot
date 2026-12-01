"""测试公共夹具：全部使用 mock 模型 + 临时索引目录，不依赖外网、不污染项目目录。"""

from __future__ import annotations

from pathlib import Path

import pytest

from app.config import Settings
from app.services import Services, build_services

PROJECT_ROOT = Path(__file__).resolve().parents[1]
KB_DIR = PROJECT_ROOT / "app" / "data" / "kb"
ORDERS_FILE = PROJECT_ROOT / "app" / "data" / "orders.json"


def make_settings(tmp_path: Path, **overrides) -> Settings:
    params = dict(
        llm_provider="mock",
        embed_provider="hash",
        vector_backend="numpy",
        index_dir=str(tmp_path / "index"),
        kb_dir=str(KB_DIR),
        orders_file=str(ORDERS_FILE),
        tickets_file=str(tmp_path / "tickets.jsonl"),
        feedback_file=str(tmp_path / "feedback.jsonl"),
        min_score=0.16,
        max_steps=5,
    )
    params.update(overrides)
    # _env_file=None：测试完全不读 .env。否则你本地一改配置（换成真模型/换维度），
    # 测试就会跟着变红——测试必须只受代码控制。
    return Settings(_env_file=None, **params)


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    return make_settings(tmp_path)


@pytest.fixture
def services(settings: Settings) -> Services:
    return build_services(settings)


@pytest.fixture
def client(services: Services):
    from fastapi.testclient import TestClient

    from app.main import create_app

    app = create_app(services.settings, services=services)
    with TestClient(app) as c:
        yield c
