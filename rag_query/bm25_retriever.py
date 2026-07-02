"""Auxiliary BM25 retriever — jieba tokenization + rank-bm25.

Lightweight consumer for the extracted keywords: tokenizes a corpus with the
same jieba segmenter used by keyword extraction, then ranks documents with
BM25. Included so the preprocessing outputs have a demonstrable consumer.
"""

import jieba
from rank_bm25 import BM25Okapi


def _tokenize(text: str) -> list[str]:
    return [t for t in jieba.lcut(text) if t.strip()]


class BM25Retriever:
    def __init__(self, corpus):
        self.corpus = list(corpus)
        self._tokenized = [_tokenize(doc) for doc in self.corpus]
        self._bm25 = BM25Okapi(self._tokenized) if self._tokenized else None

    def retrieve(self, query, top_k: int = 5) -> list[tuple[str, float]]:
        """Rank documents against ``query`` (a string or a keyword list)."""
        if self._bm25 is None:
            return []
        tokens = query if isinstance(query, list) else _tokenize(query)
        scores = self._bm25.get_scores(tokens)
        ranked = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)[:top_k]
        return [(self.corpus[i], float(score)) for i, score in ranked]
