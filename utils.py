"""公共工具函数。"""

# 切块：把长文本切成小块，相邻块之间有重叠（overlap），避免句子被切断。
# 这是 RAG 文档入库的核心步骤，ingest.py 等文件都会调用它。
def split_text(text, chunk_size=100, overlap=20):
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        if end >= len(text):
            break
        start = end - overlap
    return chunks
