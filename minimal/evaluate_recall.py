from rag import retrieve,hybrid_retrieve,answer
from test_set import test_set

GOLD_SET=[item for item in test_set if item["gold"] is not None]

def recall_at_k(search_fn,k):
    hit=0
    for item in GOLD_SET:
        results=search_fn(item["q"],top_k=k)
        if any(item["gold"] in chunk for chunk in results):
            hit+=1
    return hit/len(GOLD_SET)

print("===检索层recall@k（25题文档内）===")
for k in(1,2,3):
    v1=recall_at_k(retrieve,k)
    v2=recall_at_k(hybrid_retrieve,k)
    print(f"recall@{k}: 单路向量={v1:.0%} RRF混合={v2:.0%}")

print("\n===文档外拒答（5题）===")
refused=0
for item in test_set:
    if item["gold"] is None:
        ans=answer(item["q"])
        ok="没有相关信息" in ans
        refused+=ok
        print(f"[{'pass' if ok else 'fail'}]{item['q']}")
print(f"拒答率：{refused}/5={refused/5:.0%}")