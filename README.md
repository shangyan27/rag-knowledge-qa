# RAG 知识库问答系统

一个基于检索增强生成（RAG）的知识库问答系统。用户提问后，系统先从向量库中检索相关文档片段，再让大模型基于这些片段作答，并标注引用来源；库中没有答案时明确拒答，不编造。

## 功能

- **文档入库**：读取 TXT 文档 → 切块（带 overlap）→ 向量化 → 存入 Qdrant 向量库
- **语义检索**：问题向量化后，用余弦相似度检索最相关的片段
- **带出处回答**：大模型基于检索到的片段作答，标注引用了第几段
- **拒答机制**：库中没有相关信息时，回答"资料中没有相关信息"，不产生幻觉
- **Web 界面**：Streamlit 聊天界面 + FastAPI 后端接口
- **效果评估**：内置评测集脚本，自动统计准确率

## 技术栈

| 部分 | 选型 |
|---|---|
| 语言 | Python 3.13 |
| Web 框架 | FastAPI + uvicorn |
| 前端 | Streamlit |
| 大模型 | DeepSeek（OpenAI 兼容接口） |
| Embedding | 硅基流动 BAAI/bge-m3（1024 维） |
| 向量数据库 | Qdrant（本地嵌入模式） |
| 配置管理 | python-dotenv + .env |

## 项目结构

```
main.py          FastAPI 入口：/health 健康检查、/chat 问答接口
rag_answer.py    RAG 核心：embed / retrieve / answer 三个函数
ingest.py        文档入库脚本：读文件 → 切块 → 向量化 → 存 Qdrant
utils.py         公共工具：split_text 切块函数
llm.py           早期纯大模型问答（第 1 周，保留作对照）
web.py           Streamlit 聊天前端
evaluate.py      评测集脚本：6 道题自动判分
my_doc.txt       示例文档（关于 RAG 的科普文字）
requirements.txt 依赖清单
```

## RAG 链路

```
问题
  → embed（问题转向量）
  → retrieve（Qdrant 余弦相似度检索 Top-K 片段）
  → 片段编号拼进提示词（约束"只根据资料回答、标注出处、没有就说不知道"）
  → DeepSeek 生成回答
  → 返回带 [1][2] 引用的答案
```

## 本地运行

**1. 安装依赖**

```bash
python -m venv .venv
.venv\Scripts\activate        # Windows
pip install -r requirements.txt
```

**2. 配置密钥**

```bash
copy .env.example .env
```

编辑 `.env`，填入自己的 key：

```
DEEPSEEK_API_KEY=你的DeepSeek密钥
SILICONFLOW_API_KEY=你的硅基流动密钥
```

密钥申请：DeepSeek 在 platform.deepseek.com，硅基流动在 siliconflow.cn。`.env` 已加入 `.gitignore`，不会上传。

**3. 文档入库**（把 my_doc.txt 向量化存入 Qdrant）

```bash
python ingest.py
```

**4. 启动后端**

```bash
uvicorn main:app --reload
```

接口文档：http://127.0.0.1:8000/docs

**5. 启动前端**（另开一个终端）

```bash
streamlit run web.py
```

浏览器打开 Streamlit 给出的地址即可问答。

**6. 运行评估**

```bash
python evaluate.py
```

评测集包含有答案题和拒答题两类，自动统计准确率。

## 评估说明

`evaluate.py` 内置 6 道评测题（4 道文档内问题 + 2 道文档外问题），采用关键词匹配判分：

- 文档内题：回答包含期望关键词即为通过
- 文档外题：回答包含"没有相关信息"（成功拒答）即为通过

当前在这 6 道题上准确率 100%。注意这是小规模自建评测集，关键词判分较粗，仅作基础验证。

## 可优化方向

- 增大评测集规模，引入 LLM-as-judge 判分
- 加入 rerank 重排，提升检索精度
- 支持 PDF / Markdown 等多种文档格式
- 处理 overlap 带来的片段信息冗余
