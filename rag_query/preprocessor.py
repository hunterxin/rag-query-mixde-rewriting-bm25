"""Query preprocessing — composes rewriting and keyword extraction.

``QueryPreprocessor`` is the main entry point: it builds a ``QueryRewriter`` and
``KeywordExtractor`` over a shared DeepSeek client (from settings by default)
and returns both outputs in one call. Either sub-component can be injected for
testing.
"""

from dataclasses import dataclass

from rag_query.config import get_settings
from rag_query.deepseek_client import DeepSeekClient
from rag_query.keywords import KeywordExtractor
from rag_query.rewriter import QueryRewriter


@dataclass(frozen=True)
class PreprocessResult:
    rewritten_query: str
    rewritten_queries: list[str]
    keywords: list[str]


class QueryPreprocessor:
    def __init__(
        self,
        client=None,
        *,
        rewriter=None,
        extractor=None,
        top_k: int = 10,
        rewrite_count: int = 1,
    ):
        if rewriter is None or extractor is None:
            if client is None:
                client = DeepSeekClient(get_settings())
            if rewriter is None:
                rewriter = QueryRewriter(client, rewrite_count=rewrite_count)
            if extractor is None:
                extractor = KeywordExtractor(client, top_k=top_k)
        self.rewriter = rewriter
        self.extractor = extractor

    def process(self, query: str) -> PreprocessResult:
        rewritten_queries = self.rewriter.rewrite_many(query)
        return PreprocessResult(
            rewritten_query=rewritten_queries[0],
            rewritten_queries=rewritten_queries,
            keywords=self.extractor.extract(query),
        )
