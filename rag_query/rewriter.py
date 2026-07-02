"""Query rewriting via DeepSeek — reformulate a query for better retrieval."""

import json

_SYSTEM_PROMPT = (
    "你是一个查询改写助手，用于提升检索（BM25 / 混合检索）的效果。"
    "请将用户的原始查询改写为一个更清晰、更利于关键词匹配的查询："
    "消解歧义、补全省略信息、将口语化表达转为规范的书面表达，"
    "严格保留原意，不要回答查询本身，只输出改写后的查询文本。"
)

_MULTI_SYSTEM_PROMPT = (
    "你是一个查询改写助手，用于提升检索（BM25 / 混合检索）的效果。"
    "请基于用户的原始查询，生成 {count} 个不同写法的检索 query："
    "消解歧义、补全省略信息、将口语化表达转为规范的书面表达，"
    "每个写法都必须严格保留原意，不要回答查询本身。"
    '只输出 JSON，格式为 {{"queries": ["改写1", "改写2", ...]}}。'
)


class QueryRewriter:
    """Rewrites a user query using a DeepSeek-compatible chat client."""

    def __init__(self, client, rewrite_count: int = 1):
        self.client = client
        self.rewrite_count = max(1, rewrite_count)

    def rewrite(self, query: str) -> str:
        return self.rewrite_many(query)[0]

    def rewrite_many(self, query: str) -> list[str]:
        if self.rewrite_count == 1:
            content = self.client.chat(
                system=_SYSTEM_PROMPT, user=query, json_mode=False
            )
            return [content.strip()]

        content = self.client.chat(
            system=_MULTI_SYSTEM_PROMPT.format(count=self.rewrite_count),
            user=query,
            json_mode=True,
        )
        try:
            data = json.loads(content)
            queries = data.get("queries", [])
        except (json.JSONDecodeError, AttributeError, TypeError):
            return []
        rewrites = [
            item.strip() for item in queries if isinstance(item, str) and item.strip()
        ]
        return rewrites[: self.rewrite_count]
