"""End-to-end demo: query -> rewrite + keywords -> BM25 retrieval.

With ``DEEPSEEK_API_KEY`` set in ``.env``, runs the full LLM flow (rewrite +
keyword extraction) then retrieves with the fused keywords. Without a key, it
falls back to a dry run that demonstrates the BM25 retriever with sample
keywords so the demo always produces output.
"""

from rag_query import BM25Retriever, QueryPreprocessor
from rag_query.config import ConfigError

SAMPLE_QUERY = "我想退昨天买的东西，流程是什么"
SAMPLE_CORPUS = [
    "退款政策：购买后7天内可申请退款，需提供订单号。",
    "发货时效：下单后48小时内发货，偏远地区72小时。",
    "联系方式：客服邮箱 support@example.com，工作日9-18点响应。",
    "退换货区别：退款返还金额，换货更换商品，流程略有不同。",
    "保修服务：商品自购买起1年内非人为损坏可免费维修。",
    "支付方式：支持微信、支付宝、银行卡支付，订单可开具发票。",
]


def run_with_llm() -> None:
    pre = QueryPreprocessor(rewrite_count=3,top_k=3)
    result = pre.process(SAMPLE_QUERY)
    print("原始查询  ：", SAMPLE_QUERY)
    print("改写后查询：")
    for index, rewritten_query in enumerate(result.rewritten_queries, 1):
        print(f"  {index}. {rewritten_query}")
    print("关键词    ：", result.keywords)
    _show_retrieval(result.keywords)


def run_dry() -> None:
    print("（未配置 DEEPSEEK_API_KEY，跳过 LLM 改写/抽取，仅演示 BM25 检索）")
    keywords = ["退款", "申请", "流程"]
    print("示例关键词：", keywords)
    _show_retrieval(keywords)


def _show_retrieval(keywords) -> None:
    retriever = BM25Retriever(SAMPLE_CORPUS)
    print("\nBM25 检索结果：")
    for doc, score in retriever.retrieve(keywords, top_k=3):
        print(f"  [{score:.3f}] {doc}")


def main() -> None:
    try:
        run_with_llm()
    except ConfigError as exc:
        print(f"[跳过 LLM] {exc}\n")
        run_dry()


if __name__ == "__main__":
    main()
