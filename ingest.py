import os
import requests
from dotenv import load_dotenv
from qdrant_client import QdrantClient,models

from utils import split_text

load_dotenv()
key=os.getenv("SILICONFLOW_API_KEY")

def embed(texts):
    resp=requests.post(
        "https://api.siliconflow.cn/v1/embeddings",
        headers={"Authorization": f"Bearer {key}"},
        json={"model":"BAAI/bge-m3","input":texts},
        timeout=60,
    ).json()
    return [item["embedding"] for item in resp["data"]]

client=QdrantClient(path="./qdrant_data")

if not client.collection_exists("docs"):
    client.create_collection(
        collection_name="docs",
        vectors_config=models.VectorParams(
            size=1024,
            distance=models.Distance.COSINE,
        ),
    )

with open("my_doc.txt","r",encoding="utf-8") as f:
    text=f.read()

chunks=split_text(text,chunk_size=300,overlap=50)
vectors=embed(chunks)

points=[]
for i in range(len(chunks)):
    points.append(
        models.PointStruct(
            id=i,
            vector=vectors[i],
            payload={"text":chunks[i],"source":"my_doc.txt"},
        )
    )

client.upsert(collection_name="docs",points=points)
print("入库完成，共",len(points),"条")

client.close()