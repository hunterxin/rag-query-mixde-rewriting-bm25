# rag-query-mixde-rewriting-bm25

RAG 检索中的**查询侧预处理**：query 改写 + BM25 关键词提取，统一由 [DeepSeek](https://platform.deepseek.com/) 大模型驱动。

本项目聚焦"查询侧"——把用户原始 query 转化为更适合 BM25（乃至混合检索）的形态：

- **`QueryRewriter`**：用 DeepSeek 改写 query（消歧、补全、口语化转书面化）。
- **`KeywordExtractor`**：融合 **DeepSeek 抽取** + **jieba.analyse（TF-IDF/TextRank）** 两路关键词，去重合并。
- **`QueryPreprocessor`**：组合两者，一次返回改写后的 query 与关键词列表。
- **`BM25Retriever`**（辅助）：用 jieba 分词 + rank-bm25，按关键词检索小语料，便于演示关键词有效性。

> 设计为可复用模块，供更大的 RAG / 混合检索系统接入；不包含文档入库、稠密检索、生成等"系统侧"职责。

## 安装

需要 Python ≥ 3.10（本机 3.13 已验证）。一键建环境：

```bash
bash setup.sh
```

该脚本会：创建 `.venv` → 装 `requirements.txt` / `requirements-dev.txt` → `pip install -e .` → 拷贝 `.env.example` 为 `.env`。

激活环境：

```bash
source .venv/bin/activate
```

## 配置

在 `.env` 中填入你的 DeepSeek API key（获取：https://platform.deepseek.com/）：

```
DEEPSEEK_API_KEY=sk-xxxxxxxx
DEEPSEEK_MODEL=deepseek-chat
DEEPSEEK_BASE_URL=https://api.deepseek.com
DEEPSEEK_TIMEOUT=60
```

## 用法

```python
from rag_query import QueryPreprocessor

pre = QueryPreprocessor()            # 从 .env 自动读取配置并创建 DeepSeek 客户端
result = pre.process("怎么申请退款")
print(result.rewritten_query)        # 改写后的 query
print(result.keywords)               # 融合后的关键词列表
```

配合辅助 BM25 检索器演示：

```python
from rag_query import BM25Retriever

corpus = ["退款政策说明……", "发货时效……", "……"]
retriever = BM25Retriever(corpus)
for doc, score in retriever.retrieve(result.keywords, top_k=3):
    print(score, doc)
```

运行示例：

```bash
python examples/demo.py
```

## 测试

```bash
pytest -q                # 单测（DeepSeek 被 fake，不调用真实 API）
pytest -m integration    # 真实调用 DeepSeek 的集成测试（需配置 key）
```

## 项目结构

```
rag_query/
├── config.py             # .env 配置
├── deepseek_client.py    # DeepSeek 客户端封装（OpenAI 兼容）
├── rewriter.py           # QueryRewriter
├── keywords.py           # KeywordExtractor（LLM + 算法融合）
├── preprocessor.py       # QueryPreprocessor
└── bm25_retriever.py     # BM25Retriever（辅助）
examples/demo.py
tests/
```
