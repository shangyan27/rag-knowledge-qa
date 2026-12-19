import os
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from openai import OpenAI

load_dotenv()
sf_key=os.getenv("SILICONFLOW_API_KEY")
ds_key=os.getenv("DEEPSEEK_API_KEY")

def embed(text):
    resp=requests.post(
        "https://api.siliconflow.cn/v1/embeddings",
        headers={"Authorization":f"Bearer {sf_key}"},
        json={"model":"BAAI/bge-m3","input":text},
        timeout=60,
    ).json()
    return resp["data"][0]["embedding"]

def retrieve(question,top_k=2):
    client=QdrantClient(path="./qdrant_data")
    qvec=embed(question)
    hits=client.query_points(
        collection_name="docs",
        query=qvec,
        limit=top_k,

    ).points
    client.close()
    return [h.payload["text"] for h in hits]

def answer(question):
    chunks=retrieve(question)

    context=""
    for i,chunk in enumerate(chunks,1):
        context+=f"[{i}] {chunk}\n\n"

    prompt=f""""请只根据下面的参考资料回答问题。如果资料里没有答案，就回答“资料中没有相关信息”。回答时标注引用了第几段资料。
参考资料：
{context}

问题：{question}"""


    llm=OpenAI(api_key=ds_key,base_url="https://api.deepseek.com")
    resp=llm.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role":"system","content":"你是一个知识问答助手。"},
            {"role":"user","content":prompt}
        ]
    )
    return resp.choices[0].message.content
if __name__ == "__main__":
    print("问：什么是切块？")
    print("答：", answer("什么是切块？"))
    print()
    print("问：今天天气怎么样？")
    print("答：", answer("今天天气怎么样？"))
