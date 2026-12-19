"""FastAPI 入口。

第 1 周接口：
- GET  /health  健康检查
- POST /chat    大模型问答
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag_answer import answer

app = FastAPI(title="RAG Knowledge QA", version="0.1.0")


class ChatRequest(BaseModel):
    question: str = Field(..., min_length=1, description="用户问题")


class ChatResponse(BaseModel):
    answer: str


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.post("/chat", response_model=ChatResponse)
def chat_endpoint(req: ChatRequest) -> ChatResponse:
    try:
        result = answer(req.question)
    except Exception as e:
        # 把配置/网络/模型错误转成 500，告诉调用方原因
        raise HTTPException(status_code=500, detail=str(e))
    return ChatResponse(answer=result)
