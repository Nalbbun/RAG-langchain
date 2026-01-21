# 실습 #2: 만든 ChatGPT 어플리케이션을 gradio 인터페이스로 수정하시오. 
# 파일을 VectorDB로 변환하는 ingest.py와 해당 VectorDB를 사용하는 ask_pdf.py 두개 파일로 생성하시오. 
# 스트리밍을 사용하시오. (시간이 된다면) 파일 업로드 기능을 추가한다.

# ingest.py
import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

PDF_PATH = "../소나기.pdf"        # 입력 PDF
DB_PATH = "vector_db"          # 저장할 VectorDB 경로

def ingest():
    print("PDF 로딩 중...")
    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()

    print("텍스트 분할 중...")
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200
    )
    splits = splitter.split_documents(documents)

    print("Embedding 생성 및 VectorDB 저장 중...")
    embedding = OpenAIEmbeddings()
    vectorstore = FAISS.from_documents(splits, embedding)

    vectorstore.save_local(DB_PATH)
    print(f"VectorDB 저장 완료: {DB_PATH}")

if __name__ == "__main__":
    ingest()
