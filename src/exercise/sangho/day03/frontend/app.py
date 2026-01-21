import streamlit as st
import requests
import json

# =================================================
# 설정
# =================================================
st.set_page_config(page_title="MSA AI Guide", page_icon="@")
# =================================================
# UI 및 세션 관리
# =================================================
st.title(" AI Local Guide (Kakao API)")
st.markdown("카카오 로컬 API와 연동된 스마트 장소 추천 봇입니다.")

# 세션 초기화
if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "system", 
            "content": "당신은 센스 있는 '로컬 핫플레이스 가이드'입니다. 사용자의 질문에 맞춰 카카오 검색 도구를 적극적으로 활용하세요. 검색 결과는 [상호명](링크) 형태로 깔끔하게 추천하고, 각 장소의 특징을 요약해서 목차 형태로 나열하고 부드러운 말투로 설명해주세요."
        }
    ]
    
# 대화 기록 표시
for msg in st.session_state["messages"]:
    if msg["role"] in ["user", "assistant"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# =================================================
# 백엔드 통신 함수 (Generator)
# =================================================

BACKEND_URL = "http://127.0.0.1:8000/kakaoLocalchat"

def get_stream_from_backend(messages):
    try:
        # 백엔드로 전체 히스토리 전송
        response = requests.post(
            BACKEND_URL, 
            json={"messages": messages}, 
            stream=True
        )
        response.raise_for_status()
        
        # 청크 단위로 디코딩하여 yield
        for chunk in response.iter_content(chunk_size=None):
            if chunk:
                yield chunk.decode("utf-8")
                
    except requests.exceptions.RequestException as e:
        yield f"!! 서버 연결 오류: {e}"

# =================================================
# 입력 처리
# =================================================
if prompt := st.chat_input("질문을 입력하세요..."):
    # 1. 사용자 입력 UI 표시 및 저장
    st.chat_message("user").markdown(prompt)
    st.session_state["messages"].append({"role": "user", "content": prompt})

    # 2. 백엔드 호출 및 스트리밍 응답
    with st.chat_message("assistant"):
        # st.write_stream은 generator를 입력받아 타이핑 효과를 냅니다.
        full_response = st.write_stream(get_stream_from_backend(st.session_state["messages"]))

    # 3. 응답 저장
    st.session_state["messages"].append({"role": "assistant", "content": full_response})