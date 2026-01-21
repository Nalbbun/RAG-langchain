
#python3 -m streamlit run report3.py

import streamlit as st
import openai
import os
import time
from dotenv import load_dotenv

# 환경 변수 로드
load_dotenv("/home/seyong/.env")
openai.api_key = os.getenv("OPENAI_API_KEY")

client = openai.OpenAI()

st.set_page_config(page_title="멀티턴 ChatGPT", page_icon="💬")
st.title("ChatGPT 스트리밍 챗봇 (Streamlit)")

# 세션 상태 초기화 (멀티턴 핵심)
if "messages" not in st.session_state:
    st.session_state.messages = []

# 이전 대화 출력
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

# 사용자 입력
prompt = st.chat_input("메시지를 입력하세요")

if prompt:
    # 사용자 메시지 저장
    st.session_state.messages.append(
        {"role": "user", "content": prompt}
    )

    with st.chat_message("user"):
        st.markdown(prompt)

    # 어시스턴트 스트리밍 응답
    with st.chat_message("assistant"):
        response_placeholder = st.empty()
        full_response = ""

        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=st.session_state.messages,
            stream=True
        )

        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                full_response += delta.content
                response_placeholder.markdown(full_response)
                time.sleep(0.03)

    # 어시스턴트 응답 저장 (멀티턴 유지)
    st.session_state.messages.append(
        {"role": "assistant", "content": full_response}
    )

# 대화 초기화 버튼
if st.button("대화 초기화"):
    st.session_state.messages = []
    st.experimental_rerun()