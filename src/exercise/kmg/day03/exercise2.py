import streamlit as st
import openai
import os
import tiktoken
from dotenv import load_dotenv

load_dotenv("/home/linux/.env")
openai.api_key = os.getenv("OPENAI_API_KEY")

def count_chatml_tokens(messages, model="gpt-4o-mini"):
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    
    num_tokens = 0
    for message in messages:
        num_tokens += 4  # <|im_start|>{role}\n{content}<|im_end|>
        for key, value in message.items():
            if value is not None:
                num_tokens += len(encoding.encode(str(value)))
    num_tokens += 2
    return num_tokens

def compress_chatlogs():
    chat_logs = st.session_state['chat_logs']
    
    mid = len(chat_logs) // 2
    first_half = chat_logs[:mid]
    second_half = chat_logs[mid:]

    messages = [
        {
            "role": "system",
            "content": "다음 대화를 최대 3문장으로 간략하게 요약하세요."
        }
    ]
    messages.extend(first_half)
    
    response = openai.chat.completions.create(
        model="gpt-4o-mini", 
        messages=messages,
        max_completion_tokens=1024
    )

    summary_content = "압축된 대화: " + response.choices[0].message.content
    print(summary_content) 
    compressed = [{
        "role": "assistant",
        "content": summary_content
    }]

    st.session_state['chat_logs'] = compressed + second_half

st.title("Streamlit Chatbot (with Compression)")

if 'chat_logs' not in st.session_state:
    st.session_state['chat_logs'] = []

for message in st.session_state['chat_logs']:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("메시지를 입력하세요..."):
    st.session_state['chat_logs'].append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        message_placeholder = st.empty()
        full_response = ""
        
        messages = [
            {"role": "system", "content": "당신은 친절한 어시스턴트입니다. 사용자의 질문에 친절하게 대답하세요."}
        ]
        messages.extend(st.session_state['chat_logs'])

        stream = openai.chat.completions.create(
            model="gpt-4o-mini",
            messages=messages,
            max_completion_tokens=4096,
            stream=True
        )

        for chunk in stream:
            if chunk.choices[0].delta.content is not None:
                full_response += chunk.choices[0].delta.content
                message_placeholder.markdown(full_response + "▌") 
        
        message_placeholder.markdown(full_response)
    
    st.session_state['chat_logs'].append({"role": "assistant", "content": full_response})

    MAX_TOKENS = 1024
    current_tokens = count_chatml_tokens(st.session_state['chat_logs'])
    
    if current_tokens > MAX_TOKENS:
        with st.spinner("대화 내용이 너무 길어져 요약 중입니다..."):
            compress_chatlogs()
            st.rerun() 