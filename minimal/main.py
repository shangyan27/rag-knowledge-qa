"""FastAPI 入口。

GET  /health  健康检查
POST /chat    知识库问答（带引用 / 拒答）
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from rag import answer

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
        return ChatResponse(answer=answer(req.question))
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
