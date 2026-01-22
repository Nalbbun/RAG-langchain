
import streamlit as st
from ingest import RAG

def main():
    rag = RAG()
    st.file_uploader("파일을 업로드해주세요", key="upload_file")
    if upload_file := st.session_state["upload_file"]:
        rag.add_documents(upload_file)

    st.title("PDF chatbot")
    st.chat_input(placeholder="대화를 입력해주세요", key="chat_input")

    # 대화 내역 저장
    if "messages" not in st.session_state:
        st.session_state.messages = []

    for message in st.session_state.messages:
        # st.chat_message: 챗팅 내역을 화면에 표시
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    # := 대입과 판정을 같이함
    if user_input := st.session_state["chat_input"]:
        with st.chat_message("user"):
            st.markdown(user_input)
        st.session_state.messages.append({"role": "user", "content":user_input})

        gen = rag.get_ai_response(st.session_state.messages)
        with st.chat_message("assistant"):
            message_placeholder = st.empty()
            full_response = ""       
            full_response = gen
            message_placeholder.markdown(full_response )

            message_placeholder.markdown(full_response)
            st.session_state.messages.append({"role": "assistant", "content":full_response})

if __name__ == "__main__":
    main()