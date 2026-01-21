import streamlit as st
import requests

# =================================================
# 1. 설정 및 상수
# =================================================
st.set_page_config(page_title="Multi-Agent Chatbot", page_icon="🤖", layout="wide")

BASE_URL = "http://127.0.0.1:8000"
MODES = {
    "local": {
        "name": "카카오 로컬 가이드",
        "endpoint": "/chat/kakaoLocalchat",
        "system_prompt": "당신은 센스 있는 '로컬 핫플레이스 가이드'입니다. 사용자의 질문에 맞춰 카카오 검색 도구를 적극적으로 활용하세요. 검색 결과는 [상호명](링크) 형태로 깔끔하게 추천하고, 각 장소의 특징을 요약해서 목차 형태로 나열하고 부드러운 말투로 설명해주세요.",
        "input_placeholder": "예: 강남역 조용한 카페 찾아줘"
    },
    "stock": {
        "name": "KRX 주식 상담 봇",
        "endpoint": "/chat/krxstockChat",
        "system_prompt": "당신은 친절하고 전문적인 금융 데이터 분석가입니다. 분석 자료는 목차 형태로 보여주면서 부드럽게 설명해줘",
        "input_placeholder": "예: 삼성전자 현재가 얼마야?"
    }
}

# =================================================
# 2. 사이드바 (Navigation)
# =================================================
st.sidebar.title("AI 서비스 선택")
selected_mode_key = st.sidebar.radio(
    "사용할 챗봇을 선택하세요:",
    options=["local", "stock"],
    format_func=lambda x: MODES[x]["name"]
)

current_config = MODES[selected_mode_key]

# =================================================
# 3. 세션 상태 관리 (모드별 분리 저장)
# =================================================
# (1) 전체 대화 로그 저장소 초기화 (딕셔너리 구조)
if "chat_logs" not in st.session_state:
    st.session_state["chat_logs"] = {
        "local": [],
        "stock": []
    }

# (2) 현재 선택된 모드의 대화 기록이 비어있다면, 시스템 프롬프트 주입
if not st.session_state["chat_logs"][selected_mode_key]:
    st.session_state["chat_logs"][selected_mode_key] = [
        {"role": "system", "content": current_config["system_prompt"]}
    ]

# (3) 현재 화면에 보여줄 대화 기록 가져오기 (Pointer 참조)
# 이렇게 하면 current_messages에 추가할 때 원본 딕셔너리도 업데이트됩니다.
current_messages = st.session_state["chat_logs"][selected_mode_key]

# =================================================
# 4. 메인 UI 렌더링
# =================================================
st.title(current_config["name"])
st.caption(f"Backend Endpoint: {BASE_URL}{current_config['endpoint']}")

# 저장된 대화 기록 표시
for msg in current_messages:
    if msg["role"] in ["user", "assistant"]:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

# =================================================
# 5. 채팅 로직 및 저장
# =================================================
def get_stream_from_backend(endpoint, messages):
    try:
        response = requests.post(
            f"{BASE_URL}{endpoint}", 
            json={"messages": messages}, 
            stream=True
        )
        response.raise_for_status()
        for chunk in response.iter_content(chunk_size=None):
            if chunk:
                yield chunk.decode("utf-8")
    except Exception as e:
        yield f"통신 오류: {str(e)}"

if prompt := st.chat_input(current_config["input_placeholder"]):
    # 1. 사용자 입력 저장 (현재 모드 리스트에 append)
    st.chat_message("user").markdown(prompt)
    current_messages.append({"role": "user", "content": prompt})

    # 2. 백엔드 호출 (현재 모드의 전체 히스토리 전송)
    with st.chat_message("assistant"):
        full_response = st.write_stream(
            get_stream_from_backend(current_config["endpoint"], current_messages)
        )
    
    # 3. 봇 응답 저장 (현재 모드 리스트에 append)
    current_messages.append({"role": "assistant", "content": full_response})
    
    # (참고) current_messages는 리스트 객체를 참조하므로, 
    # st.session_state["chat_logs"][selected_mode_key] 에도 자동 반영됨.