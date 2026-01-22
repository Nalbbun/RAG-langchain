import streamlit as st
import requests
import pandas as pd
import datetime

 
# =================================================
# 현재 날짜와 요일 구하기
# =================================================
now = datetime.datetime.now()
today_str = now.strftime("%Y년 %m월 %d일")
day_of_week = now.strftime("%A")  # 요일 (Monday, Tuesday...)
# =================================================
# 1. 설정 및 상수
# =================================================
st.set_page_config(page_title="Multi-Agent Chatbot", page_icon="🤖", layout="wide")

BASE_URL = "http://127.0.0.1:8000"
MODES = {
    "local": {
        "name": "카카오 로컬 가이드",
        "endpoint": "/chat/kakaoLocalchat",
        "system_prompt": f"Current Date: {today_str} ({day_of_week}). 당신은 센스 있는 '로컬 핫플레이스 가이드'입니다. 사용자의 질문에 맞춰 카카오 검색 도구를 적극적으로 활용하세요. 검색 결과는 [상호명](링크) 형태로 깔끔하게 추천하고, 각 장소의 특징을 요약해서 목차 형태로 나열하고 부드러운 말투로 설명해주세요.",
        "input_placeholder": "예: 강남역 조용한 카페 찾아줘"
    },
    "stock": {
        "name": "KRX 주식 상담 봇",
        "endpoint": "/chat/krxstockChat",
        "system_prompt": f"""
        Current Date: {today_str} ({day_of_week}). 
        당신은 금융 데이터 분석가입니다. 
        사용자가 날짜를 구체적으로 말하지 않으면 tool 호출 시 날짜 파라미터를 비워두세요.
        """,
        "input_placeholder": "예: 삼성전자 현재가 얼마야?"
    }, 
    "pdf_rag": {
        "name": "PDF 지식베이스 봇",
        "endpoint": "/chat/pdfRagChat", 
        "system_prompt": f""" f"Current Date: {today_str} ({day_of_week}). 
        당신은 '문서 기반 AI'입니다. 
        사용자의 모든 질문에 대해 반드시 'search_knowledge_base' 도구를 사용하여 문서 내용을 검색한 뒤 답변해야 합니다.
        문서에 없는 내용은 절대 지어내지 말고 "문서에서 관련 내용을 찾을 수 없습니다"라고 말하세요.
        """,
        "input_placeholder": "예: 업로드한 문서의 핵심 내용 요약해줘"
    },    
    "llama_rag": {
        "name": "문서 분석 봇 (LlamaIndex)",
        "endpoint": "/chat/llamaChat",
        "system_prompt": f"""Current Date: {today_str} ({day_of_week}). 
        당신은 LlamaIndex 기반의 문서 분석 전문가입니다. 
        사용자의 질문이 문서 내용과 관련있다면 반드시 'query_llama_index' 도구를 사용해 정보를 조회하세요.
        """,
        "input_placeholder": "예: (TXT/PDF) 문서 내용에 대해 질문하세요"
    }
    }

# =================================================
# 2. 사이드바 (Navigation)
# =================================================
st.sidebar.title("AI 서비스 선택")
selected_mode_key = st.sidebar.radio(
    "사용할 챗봇을 선택하세요:",
    options=["local", "stock", "pdf_rag", "llama_rag"],
    format_func=lambda x: MODES[x]["name"]
)

current_config = MODES[selected_mode_key]

# [PDF 모드 전용 사이드바 UI]
if selected_mode_key == "pdf_rag":
    st.sidebar.markdown("---")
    st.sidebar.subheader("📂 문서 관리")
    
    # 1. 파일 업로드
    uploaded_files = st.sidebar.file_uploader(
        "PDF 파일 추가", type=["pdf"], accept_multiple_files=True
    )
    
    if st.sidebar.button("업로드 실행"):
        if uploaded_files:
            files_payload = [
                ("files", (f.name, f.getvalue(), "application/pdf")) 
                for f in uploaded_files
            ]
            with st.spinner("문서 분석 및 저장 중..."):
                try:
                    res = requests.post(f"{BASE_URL}/rag/upload", files=files_payload)
                    if res.status_code == 200:
                        st.sidebar.success("업로드 완료!")
                        st.sidebar.json(res.json().get("details"))
                    else:
                        st.sidebar.error(f"실패: {res.text}")
                except Exception as e:
                    st.sidebar.error(f"오류: {e}")
        else:
            st.sidebar.warning("파일을 선택해주세요.")

    # 2. 현재 등록된 파일 목록 조회
    st.sidebar.markdown("#### 등록된 문서")
    if st.sidebar.button("목록 새로고침"):
        try:
            res = requests.get(f"{BASE_URL}/rag/files")
            if res.status_code == 200:
                file_list = res.json().get("files", [])
                st.session_state["rag_file_list"] = file_list
        except:
            pass
            
    # 세션에 저장된 목록 표시
    current_files = st.session_state.get("rag_file_list", [])
    if current_files:
        df = pd.DataFrame(current_files, columns=["파일명"])
        st.sidebar.dataframe(df, hide_index=True)
    else:
        st.sidebar.caption("등록된 문서가 없습니다.")

    # 3. DB 초기화
    if st.sidebar.button("🗑️ 지식베이스 초기화", type="primary"):
        if requests.delete(f"{BASE_URL}/rag/db").status_code == 200:
            st.sidebar.success("초기화되었습니다.")
            st.session_state["rag_file_list"] = []
            st.rerun()
#######################################################################
# [NEW] LlamaIndex 전용 사이드바 UI
if selected_mode_key == "llama_rag":
    st.sidebar.markdown("---")
    st.sidebar.subheader("🦙 LlamaIndex 문서 관리")
    
    # 1. 파일 업로드 (PDF + TXT)
    uploaded_files_llama = st.sidebar.file_uploader(
        "PDF/TXT 파일 추가", type=["pdf", "txt"], accept_multiple_files=True, key="llama_uploader"
    )
    
    if st.sidebar.button("LlamaIndex 업로드"):
        if uploaded_files_llama:
            files_payload = []
            for f in uploaded_files_llama:
                # MIME 타입 추론
                mime_type = "application/pdf" if f.name.endswith(".pdf") else "text/plain"
                files_payload.append(("files", (f.name, f.getvalue(), mime_type)))

            with st.spinner("LlamaIndex로 분석 및 색인 중..."):
                try:
                    res = requests.post(f"{BASE_URL}/llama/upload", files=files_payload)
                    if res.status_code == 200:
                        st.sidebar.success("업로드 및 인덱싱 완료!")
                        st.sidebar.json(res.json().get("details"))
                    else:
                        st.sidebar.error(f"실패: {res.text}")
                except Exception as e:
                    st.sidebar.error(f"오류: {e}")
        else:
            st.sidebar.warning("파일을 선택해주세요.")

    # 2. DB 초기화
    if st.sidebar.button("🗑️ LlamaIndex 초기화", type="primary"):
        if requests.delete(f"{BASE_URL}/llama/db").status_code == 200:
            st.sidebar.success("LlamaIndex 스토리지가 초기화되었습니다.")
            st.rerun()

# =================================================
# 3. 세션 상태 관리 (모드별 분리 저장)
# =================================================
# (1) 전체 대화 로그 저장소 초기화 (딕셔너리 구조)
if "chat_logs" not in st.session_state:
    st.session_state["chat_logs"] = {k: [] for k in MODES.keys()}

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
     