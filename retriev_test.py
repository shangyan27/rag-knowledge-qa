import os
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient

load_dotenv()
key=os.getenv("SILICONFLOW_API_KEY")

def embed(text):
    resp=requests.post(
        "https://api.siliconflow.cn/v1/embeddings",
        headers={"Authorization":f"Bearer {key}"},
        json={"model":"BAAI/bge-m3","input":text},
        timeout=60,
    ).json()
    return resp["data"][0]["embedding"]

client=QdrantClient(path="./qdrant_data")

question="什么是切块"
qvec=embed(question)

hits=client.query_points(
    collection_name="docs",
    query=qvec,
    limit=2,
).points

print("问题：",question)
for h in hits:
    print("相似度",round(h.score,3))
    print("内容",h.payload["text"][:60])
    print("---")

client.close()