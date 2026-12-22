# RAG 知识库问答（精简版）

核心主干：`rag.py`（切块 / 向量化 / 检索 / 回答），其余文件只做入口。

## 文件

```
rag.py           核心：split_text / embed / retrieve / answer
ingest.py        文档入库：读文件 -> 切块 -> 向量化 -> Qdrant
main.py          FastAPI：/health、/chat
web.py           Streamlit 页面
evaluate.py      评测集（6 题）
my_doc.txt       示例文档
requirements.txt 依赖
.env.example     密钥模板（复制为 .env 填 key）
```

## 运行

1. 装依赖：`pip install -r requirements.txt`（或复用上级目录的 `.venv`）
2. 配密钥：复制 `.env.example` 为 `.env`，填 DeepSeek 和硅基流动的 key
3. 入库：`python ingest.py`
4. 起后端：`uvicorn main:app --reload`
5. 起页面：`streamlit run web.py`（另开一个终端）
6. 跑评测：`python evaluate.py`
