"""文档入库：读文件 -> 切块 -> 向量化 -> 写入 Qdrant。

用法：python ingest.py
"""

from qdrant_client import QdrantClient, models

from rag import CHUNK_SIZE, COLLECTION, OVERLAP, QDRANT_PATH, embed, split_text


def ingest(path="my_doc.txt"):
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()

    chunks = split_text(text, CHUNK_SIZE, OVERLAP)
    vectors = embed(chunks)

    client = QdrantClient(path=QDRANT_PATH)
    try:
        if not client.collection_exists(COLLECTION):
            client.create_collection(
                collection_name=COLLECTION,
                vectors_config=models.VectorParams(
                    size=1024, distance=models.Distance.COSINE
                ),
            )
        points = [
            models.PointStruct(
                id=i,
                vector=vectors[i],
                payload={"text": chunks[i], "source": path},
            )
            for i in range(len(chunks))
        ]
        client.upsert(collection_name=COLLECTION, points=points)
    finally:
        client.close()

    print(f"入库完成，共 {len(points)} 条")
    return len(points)


if __name__ == "__main__":
    ingest()
