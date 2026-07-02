"""Tests for rag_query.keywords — KeywordExtractor (LLM + jieba.analyse fusion)."""

from rag_query.keywords import KeywordExtractor


def test_extract_returns_llm_keywords_first(fake_client_factory):
    client = fake_client_factory(json_content='{"keywords": ["退款", "流程"]}')
    extractor = KeywordExtractor(client)
    result = extractor.extract("怎么申请退款流程")
    assert result[:2] == ["退款", "流程"]


def test_extract_falls_back_to_algo_when_llm_empty(fake_client_factory):
    client = fake_client_factory(json_content='{"keywords": []}')
    extractor = KeywordExtractor(client)
    result = extractor.extract("退款流程申请")
    assert len(result) > 0
    assert "退款" in result


def test_extract_dedupes_overlap_between_llm_and_algo(fake_client_factory):
    client = fake_client_factory(json_content='{"keywords": ["退款"]}')
    extractor = KeywordExtractor(client)
    result = extractor.extract("退款流程")
    assert result.count("退款") == 1


def test_extract_respects_top_k(fake_client_factory):
    client = fake_client_factory(json_content='{"keywords": ["a", "b", "c", "d", "e"]}')
    extractor = KeywordExtractor(client, top_k=3)
    result = extractor.extract("a b c d e 退款流程")
    assert len(result) <= 3


def test_extract_handles_malformed_llm_json_gracefully(fake_client_factory):
    client = fake_client_factory(json_content="not json")
    extractor = KeywordExtractor(client)
    result = extractor.extract("退款流程申请")
    assert len(result) > 0  # algo path still produces keywords


def test_extract_normalizes_whitespace_in_keywords(fake_client_factory):
    client = fake_client_factory(json_content='{"keywords": [" 退款 ", "流程"]}')
    extractor = KeywordExtractor(client)
    result = extractor.extract("怎么申请退款流程")
    assert "退款" in result
    assert " 退款 " not in result
