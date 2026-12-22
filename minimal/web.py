"""Streamlit 页面：提问 -> 调 FastAPI 后端 -> 显示带引用的回答。"""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.title("RAG 知识库问答")

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

question = st.chat_input("输入你的问题")
if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            resp = requests.post(API_URL, json={"question": question}, timeout=60)
            resp.raise_for_status()
            ans = resp.json()["answer"]
        except Exception as e:
            ans = f"请求失败：{e}"
        st.markdown(ans)

    st.session_state.messages.append({"role": "assistant", "content": ans})
