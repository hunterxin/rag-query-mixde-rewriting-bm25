"""Keyword extraction — fuses DeepSeek LLM keywords with jieba.analyse.

The LLM provides semantically-aware terms; jieba.analyse (TF-IDF + TextRank)
provides algorithmic terms that match how BM25 tokenizes. The two are merged
with LLM keywords first (higher precision) and de-duplicated.
"""

import json

import jieba.analyse

_LLM_SYSTEM_PROMPT = (
    "你是一个关键词抽取助手，用于增强 BM25 检索。"
    "从用户的查询中抽取核心关键词（名词、术语、实体）。"
    '只输出 JSON，格式为 {"keywords": ["词1", "词2", ...]}，2-8 个为宜。'
)


class KeywordExtractor:
    """Extracts BM25-oriented keywords by fusing LLM and jieba.analyse output."""

    def __init__(self, client, top_k: int = 10):
        self.client = client
        self.top_k = top_k

    def extract(self, query: str) -> list[str]:
        llm_keywords = self._llm_extract(query)
        algo_keywords = self._algo_extract(query)
        merged = self._merge(llm_keywords, algo_keywords)
        return merged[: self.top_k]

    def _llm_extract(self, query: str) -> list[str]:
        content = self.client.chat(
            system=_LLM_SYSTEM_PROMPT, user=query, json_mode=True
        )
        try:
            data = json.loads(content)
            keywords = data.get("keywords", [])
        except (json.JSONDecodeError, AttributeError, TypeError):
            return []
        return [self._normalize(k) for k in keywords if isinstance(k, str)]

    def _algo_extract(self, query: str) -> list[str]:
        top = max(self.top_k, 20)
        tags = jieba.analyse.extract_tags(query, topK=top)
        rank = jieba.analyse.textrank(query, topK=top)
        merged: list[str] = []
        seen: set[str] = set()
        for term in tags + rank:
            norm = self._normalize(term)
            if norm and norm not in seen:
                seen.add(norm)
                merged.append(norm)
        return merged

    def _merge(self, llm: list[str], algo: list[str]) -> list[str]:
        merged: list[str] = []
        seen: set[str] = set()
        for keyword in llm + algo:
            if keyword and keyword not in seen:
                seen.add(keyword)
                merged.append(keyword)
        return merged

    @staticmethod
    def _normalize(keyword: str) -> str:
        return keyword.strip()
