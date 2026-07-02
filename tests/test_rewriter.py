"""Tests for rag_query.rewriter — QueryRewriter (DeepSeek)."""

import json

from rag_query.rewriter import QueryRewriter


def test_rewrite_returns_client_response(fake_client_factory):
    client = fake_client_factory(content="改写后的查询")
    rewriter = QueryRewriter(client)
    assert rewriter.rewrite("怎么退款") == "改写后的查询"


def test_rewrite_passes_original_query_in_user_message(fake_client_factory):
    client = fake_client_factory(content="x")
    rewriter = QueryRewriter(client)
    rewriter.rewrite("怎么申请退款")
    assert client.calls[0]["user"] == "怎么申请退款"


def test_rewrite_strips_surrounding_whitespace(fake_client_factory):
    client = fake_client_factory(content="  改写后  \n")
    rewriter = QueryRewriter(client)
    assert rewriter.rewrite("q") == "改写后"


def test_rewrite_sets_retrieval_oriented_system_prompt(fake_client_factory):
    client = fake_client_factory(content="x")
    rewriter = QueryRewriter(client)
    rewriter.rewrite("q")
    system = client.calls[0]["system"]
    assert "改写" in system or "检索" in system
    assert client.calls[0]["json_mode"] is False


def test_rewrite_many_returns_requested_rewrites(fake_client_factory):
    client = fake_client_factory(
        content=json.dumps({"queries": ["改写一", "改写二", "改写三"]}, ensure_ascii=False)
    )
    rewriter = QueryRewriter(client, rewrite_count=3)
    assert rewriter.rewrite_many("怎么退款") == ["改写一", "改写二", "改写三"]
    assert "3" in client.calls[0]["system"]
    assert client.calls[0]["json_mode"] is True


def test_rewrite_returns_first_rewrite_when_multiple_requested(fake_client_factory):
    client = fake_client_factory(
        content=json.dumps({"queries": ["改写一", "改写二"]}, ensure_ascii=False)
    )
    rewriter = QueryRewriter(client, rewrite_count=2)
    assert rewriter.rewrite("怎么退款") == "改写一"
