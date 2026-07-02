"""Tests for rag_query.preprocessor — QueryPreprocessor composition."""

import pytest

from rag_query.config import ConfigError
from rag_query.preprocessor import PreprocessResult, QueryPreprocessor


def test_process_returns_rewritten_query_and_keywords(fake_client_factory):
    client = fake_client_factory(
        content="改写后的查询",
        json_content='{"keywords": ["退款", "流程"]}',
    )
    pre = QueryPreprocessor(client=client)
    result = pre.process("怎么申请退款流程")
    assert isinstance(result, PreprocessResult)
    assert result.rewritten_query == "改写后的查询"
    assert result.rewritten_queries == ["改写后的查询"]
    assert result.keywords[:2] == ["退款", "流程"]


def test_process_calls_both_rewrite_and_extract(fake_client_factory):
    client = fake_client_factory(
        content="改写后",
        json_content='{"keywords": ["退款"]}',
    )
    pre = QueryPreprocessor(client=client)
    pre.process("怎么退款")
    # rewriter (json_mode=False) + extractor (json_mode=True) each call chat once
    assert len(client.calls) == 2
    modes = {c["json_mode"] for c in client.calls}
    assert modes == {False, True}


def test_process_returns_multiple_rewritten_queries():
    class FakeClient:
        def __init__(self):
            self.responses = [
                '{"queries": ["改写一", "改写二", "改写三"]}',
                '{"keywords": ["退款"]}',
            ]
            self.calls = []

        def chat(self, system, user, json_mode=False):
            self.calls.append({"system": system, "user": user, "json_mode": json_mode})
            return self.responses.pop(0)

    pre = QueryPreprocessor(client=FakeClient(), rewrite_count=3)
    result = pre.process("怎么退款")
    assert result.rewritten_query == "改写一"
    assert result.rewritten_queries == ["改写一", "改写二", "改写三"]


def test_default_constructor_raises_without_api_key(monkeypatch):
    monkeypatch.setattr("rag_query.config.load_dotenv", lambda *a, **k: False)
    monkeypatch.delenv("DEEPSEEK_API_KEY", raising=False)
    with pytest.raises(ConfigError):
        QueryPreprocessor()
