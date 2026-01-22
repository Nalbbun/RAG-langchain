# pip install streamlit
# pip install llama-index
# pip install docx2txt
# pip install pydantic==2.7.1
# pip install pydantic_core==2.18.2
print("test")
#1. llama_index와 Streamlit을 사용하여 인덱스된 파일에 대해서 답변하는 어플리케이션을 작성하시오.
import os
import streamlit as st

from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
    Settings,
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from llama_index.core.node_parser import SentenceSplitter
from dotenv import load_dotenv
load_dotenv("/home/seyong/.env")

# Embedding 설정
Settings.llm = OpenAI(
    model = os.getenv("OPENAI_DEFAULT_MODEL"),
    temperature=0.2,
)

Settings.embed_model = OpenAIEmbedding(
    model="text-embedding-3-small"
)

Settings.node_parser = SentenceSplitter(
    chunk_size=512,
    chunk_overlap=20
)
# 인덱스 로딩 
PERSIST_DIR = "./storage"

@st.cache_resource
def load_or_create_index():
    if os.path.exists(PERSIST_DIR):
        storage_context = StorageContext.from_defaults(
            persist_dir=PERSIST_DIR
        )
        index = load_index_from_storage(storage_context)
    else:
        BASE_DIR = os.path.dirname(os.path.abspath(__file__))
        DATA_DIR = os.path.join(BASE_DIR, "data")
        documents = SimpleDirectoryReader(DATA_DIR).load_data()
        index = VectorStoreIndex.from_documents(documents)
        index.storage_context.persist(persist_dir=PERSIST_DIR)

    return index

index = load_or_create_index()

st.title("llama_index 문서 질의응답")
st.write("data 폴더에 있는 문서를 기반으로 질문에 답변합니다.")

query = st.text_input("질문을 입력하세요")
if query:
    with st.spinner("답변 생성 중..."):
        query_engine = index.as_query_engine(similarity_top_k=5)
        response = query_engine.query(query)
    st.subheader("💡 답변")
    st.write(response.response)

#2. llama_index와 Streamlit을 사용하여 인덱스된 파일에 대해서 답변하는 어플리케이션을 멀티턴으로 바꾸시오.

#3. llama_index와 Streamlit을 사용하여 파일을 업로드하고 업로드한 파일 전체에 대해서 설명하는 어플리케이션을 작성하시오.

#4. 실습 #3의 어플리케이션에서 파일을 리스트업하고 삭제할 수 있는 인터페이스를 작성하시오.

#5. 실습 #4의 어플리케이션을 파일 추가/삭제시 현재의 인덱스에 추가/삭제하는 방식으로 변경하시오.