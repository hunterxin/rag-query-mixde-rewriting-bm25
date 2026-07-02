"""Tests for rag_query.bm25_retriever — BM25Retriever (jieba + rank-bm25)."""

from rag_query.bm25_retriever import BM25Retriever

CORPUS = [
    "退款政策：购买后7天内可申请退款。",
    "发货时效：下单后48小时内发货。",
    "联系方式：请发送邮件至客服。",
]


def test_retrieve_ranks_relevant_doc_first():
    r = BM25Retriever(CORPUS)
    results = r.retrieve("退款", top_k=3)
    assert results[0][0] == CORPUS[0]


def test_retrieve_relevant_doc_has_positive_score():
    # Guards against degenerate IDF (a term in >= half the docs scores 0) and
    # query/corpus tokenization mismatches — both silently produce all-zero
    # scores while a stable sort still puts the right doc first.
    r = BM25Retriever(CORPUS)
    results = r.retrieve("退款", top_k=3)
    assert results[0][1] > 0


def test_retrieve_accepts_keyword_list():
    r = BM25Retriever(CORPUS)
    results = r.retrieve(["退款"], top_k=3)
    assert results[0][0] == CORPUS[0]


def test_retrieve_respects_top_k():
    r = BM25Retriever(CORPUS)
    results = r.retrieve("退款", top_k=2)
    assert len(results) == 2


def test_retrieve_returns_float_scores():
    r = BM25Retriever(CORPUS)
    for _doc, score in r.retrieve("退款", top_k=3):
        assert isinstance(score, float)


def test_retrieve_empty_corpus_returns_empty():
    r = BM25Retriever([])
    assert r.retrieve("退款", top_k=3) == []
