"""封装大模型调用。

第 1 周：只负责一问一答。
后续第 3 周会在这里扩展 RAG 的 prompt 拼接。
"""

import os

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

SYSTEM_PROMPT = "你是一个毒舌但专业的编程导师。每次回答都要犀利、带点挖苦，但内容必须专业准确，喜欢用比喻。"


def get_client() -> OpenAI:
    """按需创建客户端，密钥缺失时报清楚的错误。"""
    api_key = os.getenv("DEEPSEEK_API_KEY")
    if not api_key:
        raise RuntimeError("未配置 DEEPSEEK_API_KEY，请先复制 .env.example 为 .env 并填入 key")

    return OpenAI(
        api_key=api_key,
        base_url=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
    )


def chat(question: str) -> str:
    """发送一个问题给 DeepSeek，返回回答文本。"""
    response = get_client().chat.completions.create(
        model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"),
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ],
        temperature=0.3,
    )
    return response.choices[0].message.content or ""
