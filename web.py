"""Streamlit 前端（第 1 周最小版）。

先启动后端：uvicorn main:app --reload
再启动前端：streamlit run web.py
"""

import requests
import streamlit as st

API_URL = "http://127.0.0.1:8000/chat"

st.title("袁尚彦的ai回答")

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
            answer = resp.json()["answer"]
        except Exception as e:
            answer = f"请求失败：{e}"
        st.markdown(answer)

    st.session_state.messages.append({"role": "assistant", "content": answer})
