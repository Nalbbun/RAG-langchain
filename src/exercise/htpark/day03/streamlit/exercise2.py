# 실습 #1: gradio로 만든 멀티턴 채팅 어플리케이션을 streamlit으로 유사하게 구현하시오.

import os
import streamlit as st
import openai
import tiktoken
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv("/home/ubuntu/work/.env")
openai.api_key = os.getenv("OPENAI_API_KEY")

st.set_page_config(page_title="멀티턴 ChatGPT", layout="centered")
st.title("멀티턴 채팅 (Streamlit)")

if "messages" not in st.session_state:
    st.session_state.messages = []

def count_chatml_tokens(messages: List[Dict[str, str]], model="gpt-4o-mini"):
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")

    num_tokens = 0
    for message in messages:
        num_tokens += 4
        for value in message.values():
            num_tokens += len(encoding.encode(str(value)))
    num_tokens += 2
    return num_tokens

def compress_chatlogs():
    logs = st.session_state.messages
    mid = len(logs) // 2

    first_half = logs[:mid]
    second_half = logs[mid:]

    messages = [
        {"role": "system", "content": "다음 대화를 최대 3문장으로 요약하세요."}
    ] + first_half

    response = openai.chat.completions.create(
        model="gpt-5-mini",
        messages=messages,
        max_completion_tokens=1024
    )

    compressed = [{
        "role": "assistant",
        "content": "압축된 대화: " + response.choices[0].message.content
    }]

    st.session_state.messages = compressed + second_half

def stream_response(user_text: str):
    st.session_state.messages.append({
        "role": "user",
        "content": user_text
    })

    messages = [
        {
            "role": "system",
            "content": "당신은 친절한 어시스턴트입니다. 사용자의 질문에 친절하게 대답하세요."
        }
    ] + st.session_state.messages

    stream = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=messages,
        max_completion_tokens=1024,
        stream=True
    )

    full_response = ""
    for chunk in stream:
        delta = chunk.choices[0].delta
        if delta.content:
            full_response += delta.content
            yield delta.content

    st.session_state.messages.append({
        "role": "assistant",
        "content": full_response
    })

    if count_chatml_tokens(st.session_state.messages) > 1024:
        compress_chatlogs()

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

user_input = st.chat_input("메시지를 입력하세요")

if user_input:

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.chat_message("assistant"):
        st.write_stream(stream_response(user_input))
