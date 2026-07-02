"""Integration test: real DeepSeek API call.

Skipped unless ``DEEPSEEK_API_KEY`` is set, so the default suite stays green and
free. Run explicitly with: ``pytest -m integration``.
"""

import os

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.skipif(
    not os.environ.get("DEEPSEEK_API_KEY"), reason="DEEPSEEK_API_KEY not set"
)
def test_preprocessor_calls_real_deepseek():
    from rag_query import QueryPreprocessor

    pre = QueryPreprocessor()
    result = pre.process("怎么申请退款")
    assert isinstance(result.rewritten_query, str) and result.rewritten_query
    assert isinstance(result.keywords, list) and result.keywords
