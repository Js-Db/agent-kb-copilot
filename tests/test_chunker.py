"""切块单元测试：验证长度约束、重叠、边界输入。"""

from __future__ import annotations

import pytest

from app.rag.chunker import chunk_documents, split_sections, split_text
from app.rag.loader import Document, load_documents


def test_split_short_text_single_chunk():
    assert split_text("退款政策：7 天无理由。", size=100) == ["退款政策：7 天无理由。"]


def test_split_long_text_within_budget_and_overlap():
    text = "\n\n".join(f"第{i}段：" + "云枢" * 60 for i in range(6))
    chunks = split_text(text, size=200, overlap=40)
    assert len(chunks) > 1
    for c in chunks:
        # 允许重叠部分带来的少量超出
        assert len(c) <= 200 + 40 + 2
    # 相邻块应存在重叠内容（前缀来自上一块尾部）
    assert chunks[1].startswith(chunks[0][-40:])


def test_split_rejects_bad_size():
    with pytest.raises(ValueError):
        split_text("abc", size=0)


def test_chunk_ids_unique():
    docs = [
        Document(doc_id="a.md", title="A", text="内容" * 200),
        Document(doc_id="b.md", title="B", text="内容" * 200),
    ]
    chunks = chunk_documents(docs)
    ids = [c.chunk_id for c in chunks]
    assert len(ids) == len(set(ids))
    assert all(c.doc_id in {"a.md", "b.md"} for c in chunks)


def test_split_sections_by_heading():
    text = (
        "# 文档标题\n\n"
        "## 退款规则\n\n年付套餐在 7 日内可全额退款，超过 7 日按剩余月份退款。\n\n"
        "## 退款流程\n\n控制台提交申请，财务 2 个工作日内审核，到账 1-5 个工作日。\n"
    )
    sections = split_sections(text)
    titles = [t for t, _ in sections]
    assert titles == ["退款规则", "退款流程"]
    assert "7 日" in sections[0][1]
    assert "# 文档标题" not in "".join(b for _, b in sections)


def test_short_section_is_merged():
    text = "## 说明\n\n短。\n\n## 详细规则\n\n这里是足够长的详细规则说明，用于验证过短小节会被合并到下一节。\n"
    sections = split_sections(text)
    assert len(sections) == 1
    assert "短。" in sections[0][1]


def test_chunk_title_includes_section():
    doc = Document(
        doc_id="d.md",
        title="售后政策",
        text="## 退款规则\n\n年付套餐在首次开通后 7 个自然日内可申请全额退款，无需说明理由。\n",
    )
    chunks = chunk_documents([doc])
    assert chunks[0].title == "售后政策 / 退款规则"
    assert "退款规则" in chunks[0].text


def test_load_documents_skips_empty_and_unknown(tmp_path):
    (tmp_path / "ok.md").write_text("# 标题\n\n正文内容", encoding="utf-8")
    (tmp_path / "empty.md").write_text("   ", encoding="utf-8")
    (tmp_path / "img.png").write_bytes(b"\x89PNG")
    docs = load_documents(tmp_path)
    assert len(docs) == 1
    assert docs[0].title == "标题"
