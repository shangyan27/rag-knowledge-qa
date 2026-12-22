"""RAG 知识库问答 —— 核心主干。

切块 split_text / 向量化 embed / 检索 retrieve / 回答 answer
页面、接口、入库脚本都只从这里 import。
"""

import os
import re
import jieba
from rank_bm25 import BM25Okapi

import requests
from dotenv import load_dotenv
from openai import OpenAI
from qdrant_client import QdrantClient

RRF_K=60

load_dotenv()

SILICONFLOW_KEY = os.getenv("SILICONFLOW_API_KEY")
DEEPSEEK_KEY = os.getenv("DEEPSEEK_API_KEY")

EMBED_URL = "https://api.siliconflow.cn/v1/embeddings"
EMBED_MODEL = "BAAI/bge-m3"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
DEEPSEEK_MODEL = "deepseek-chat"

QDRANT_PATH = "./qdrant_data"
COLLECTION = "docs"
CHUNK_SIZE = 300
OVERLAP = 50
TOP_K = 2
RERANK_CANDIDATES=5

def split_sections(text):
    sections=[]
    current=[]
    for line in text.splitlines():
        if re.match(r"^#{1,6}\s",line):
            if current:
                sections.append("\n".join(current).strip())
            current=[line]
        else:
            current.append(line)

    if current:
        sections.append("\n".join(current).strip())
    return [s for s in sections if s]


def split_text(text, chunk_size=CHUNK_SIZE, overlap=OVERLAP):
    chunks = []
    for section in split_sections(text):
        lines=section.splitlines()
        if len(lines)==1:
            continue
        if len(section)<=chunk_size:
            chunks.append(section)
            continue

        
        title=lines[0]
        body="\n".join(lines[1:])
        start=0
        while start<len(body):
            end=start+chunk_size
            chunks.append(title+"\n"+body[start:end])
            if end>=len(body):
                break
            start=end-overlap
    return chunks


def embed(inputs):
    """文本 -> 向量。传 str 返回一条向量，传 list 返回多条向量。"""
    single = isinstance(inputs, str)
    payload = {"model": EMBED_MODEL, "input": inputs if single else list(inputs)}
    resp = requests.post(
        EMBED_URL,
        headers={"Authorization": f"Bearer {SILICONFLOW_KEY}"},
        json=payload,
        timeout=60,
    ).json()
    vectors = [item["embedding"] for item in resp["data"]]
    return vectors[0] if single else vectors

def tokenize(text):
    return [w for w in jieba.lcut(text) if w.strip()]

def load_chunks():
    client=QdrantClient(path=QDRANT_PATH)
    try:
        points,_=client.scroll(
            collection_name=COLLECTION,limit=1000,with_payload=True
        )
        return [p.payload["text"] for p in points]
    finally:
        client.close()

def bm25_search(question,top_k=TOP_K):
    chunks=load_chunks()
    corpus=[tokenize(c) for c in chunks]
    bm25=BM25Okapi(corpus)
    scores=bm25.get_scores(tokenize(question))
    order=sorted(range(len(scores)),key=lambda i:scores[i],reverse=True)
    return [chunks[i] for i in order[:top_k]]
    



def retrieve(question, top_k=TOP_K):
    client = QdrantClient(path=QDRANT_PATH)
    try:
        qvec = embed(question)
        hits = client.query_points(
            collection_name=COLLECTION, query=qvec, limit=top_k
        ).points
        return [h.payload["text"] for h in hits]
    finally:
        client.close()


def hybrid_retrieve(question,top_k=TOP_K,candidate_k=5):
    vec_chunks=retrieve(question,top_k=candidate_k)
    bm_chunks=bm25_search(question,top_k=candidate_k)

    scores={}

    for rank,chunk in enumerate(vec_chunks,1):
        scores[chunk]=scores.get(chunk,0)+1/(RRF_K+rank)
    for rank,chunk in enumerate(bm_chunks,1):
        scores[chunk]=scores.get(chunk,0)+1/(RRF_K+rank)

    ranked=sorted(scores.items(),key=lambda x:x[1],reverse=True)
    return [chunk for chunk,_ in ranked[:top_k]]

def rerank(question,chunks,top_k=TOP_K):
    if len(chunks)<=top_k:
        return chunks

    lines=[]
    for i,chunk in enumerate(chunks,1):
        lines.append(f"[{i}]{chunk}")
    prompt=(
        "请判断每个资料片段与问题的相关程度，打 0 到 10 分。\n"
        "只输出每行一个「序号:分数」，不要输出其他内容。\n"
        f"问题：{question}\n"
        "资料：\n" + "\n\n".join(lines)
    )
    llm=OpenAI(api_key=DEEPSEEK_KEY,base_url=DEEPSEEK_BASE_URL)
    resp=llm.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role":"system","content":"你是一个相关性打分助手"},
            {"role":"user","content":prompt},
        ],
    )
    text=resp.choices[0].message.content
    pairs=re.findall(r"(\d+)\s*[:：]\s*(\d+(?:\.\d+)?)", text)
    scored=[(int(idx),float(score)) for idx,score in pairs]
    if not scored:
        return chunks[:top_k]
    scored.sort(key=lambda x:x[1],reverse=True)
    return [chunks[idx-1] for idx,_ in scored[:top_k]]




def answer(question):
    candidates=hybrid_retrieve(question,top_k=RERANK_CANDIDATES)
    chunks = rerank(question,candidates,top_k=TOP_K)
    context = "".join(f"[{i}] {chunk}\n\n" for i, chunk in enumerate(chunks, 1))
    prompt = (
        "请只根据下面的参考资料回答问题。如果资料里没有答案，就回答“资料中没有相关信息”。"
        "回答时标注引用了第几段资料。\n"
        f"参考资料：\n{context}\n问题：{question}"
    )
    llm = OpenAI(api_key=DEEPSEEK_KEY, base_url=DEEPSEEK_BASE_URL)
    resp = llm.chat.completions.create(
        model=DEEPSEEK_MODEL,
        messages=[
            {"role": "system", "content": "你是一个知识问答助手。"},
            {"role": "user", "content": prompt},
        ],
    )
    return resp.choices[0].message.content
