"""评测集：文档内 4 题 + 文档外 2 题，关键词判分。"""

from rag import answer

test_set = [
    {"q": "什么是切块？", "expect": "切成小段"},
    {"q": "为什么要设置 overlap？", "expect": "重叠"},
    {"q": "RAG 解决了大模型的什么问题？", "expect": "幻觉"},
    {"q": "召回率是什么？", "expect": "找回来的比例"},
    {"q": "今天天气怎么样？", "expect": "__无答案__"},
    {"q": "1+1等于几？", "expect": "__无答案__"},
]

correct = 0
for item in test_set:
    ans = answer(item["q"])
    if item["expect"] == "__无答案__":
        ok = "没有相关信息" in ans
    else:
        ok = item["expect"] in ans
    if ok:
        correct += 1
    flag = "pass" if ok else "fail"
    print(f"[{flag}] {item['q']} -> {ans[:60]}")

print(f"\n准确率：{correct}/{len(test_set)} = {correct/len(test_set):.0%}")
