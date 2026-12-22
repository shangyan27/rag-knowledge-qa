# RAG 知识库问答（v2：混合检索 + Rerank）

在 v1 单路向量检索的基础上升级为工程化 RAG：结构化切块 + 向量/BM25 双路召回 + RRF 融合 + LLM Rerank 精排，回答附引用编号、库外问题拒答。

## 检索链路

```
问题
 ├─ 向量路：embed(问题) -> Qdrant 余弦相似度 Top-K        [retrieve]
 └─ 关键词路：jieba 分词 -> BM25 打分 Top-K               [bm25_search]
        ↓  RRF 融合（score = Σ 1/(60 + rank)）            [hybrid_retrieve]
        ↓  取前 5 个候选
        ↓  LLM 精排（DeepSeek 逐块打 0-10 分，重排取前 2） [rerank]
        ↓  拼进 prompt
DeepSeek 生成 -> 带 [1][2] 引用的回答 / 拒答              [answer]
```

核心文件 `rag.py` 集中了全部逻辑：`split_sections`、`split_text`、`embed`、`tokenize`、`load_chunks`、`bm25_search`、`retrieve`、`hybrid_retrieve`、`rerank`、`answer`。

## 文件

```
rag.py              核心主干：切块 / 向量化 / 双路检索 / RRF / Rerank / 生成
ingest.py           文档入库：读文件 -> 结构化切块 -> 向量化 -> Qdrant
main.py             FastAPI：GET /health、POST /chat
web.py              Streamlit 问答页面
evaluate.py         端到端评测（6 题，关键词判分）
evaluate_recall.py  检索层评测（recall@k 对比 + 拒答率）
test_set.py         30 题评测集（25 文档内 + 5 文档外）
my_doc.txt          示例文档（Markdown 标题分节）
requirements.txt    依赖
.env.example        密钥模板（复制为 .env 填 key）
```

## 运行

1. 装依赖：`pip install -r requirements.txt`
2. 配密钥：复制 `.env.example` 为 `.env`，填 `DEEPSEEK_API_KEY` 和 `SILICONFLOW_API_KEY`
3. 入库：`python ingest.py`
4. 起后端：`uvicorn main:app --reload`
5. 起页面：`streamlit run web.py`（另开一个终端）
6. 跑评测：`python evaluate.py`（端到端）、`python evaluate_recall.py`（检索层）

## 评测结果

示例文档 5 个 Markdown 小节，评测集 25 题文档内 + 5 题文档外：

| 指标 | 单路向量（v1） | RRF 混合（v2） |
|---|---|---|
| recall@1 | 88% | 92% |
| recall@2 | 100% | 100% |
| recall@3 | 100% | 100% |

- 端到端准确率（6 题）：6/6 = 100%
- 文档外拒答率（5 题）：5/5 = 100%

说明：示例文档仅 5 块，recall@2 已饱和，故 recall@1 的 88%→92% 差距较小；换更大的多节文档可观察到更明显的召回差异。

## 与 v1 的区别

| 维度 | v1 | v2 |
|---|---|---|
| 切块 | 按字符硬切（300/50） | 按 Markdown 标题分节，长节内滑窗 |
| 检索 | 单路向量 | 向量 + BM25 双路 RRF 融合 |
| 精排 | 无 | LLM Rerank |
| 评测 | 6 题 | 30 题 + recall@k 对比 |
