from dotenv import load_dotenv
import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough

import os
# 환경변수 로드
load_dotenv("/home/heeju/lecture/kosa-rag-2026-1st/.env")
# 현재 실행 파일 위치
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
class RAG:
    def __init__(self, file_path=f"{BASE_DIR}/소나기.pdf"):
        self.file_path = file_path
        self.vectorstore = None
        self.__init_vdb()

    @st.cache_resource
    def get_db(self):
        return FAISS.load_local("faiss-nj-rain", embeddings=OpenAIEmbeddings(), allow_dangerous_deserialization=True)

    def __init_vdb(self):
        try:
            self.vectorstore = self.get_db()
        except:
            # pdf 파일 로드
            loader = PyPDFLoader(self.file_path)
            documents = loader.load()
            # 파일 파싱
            text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
            docs = text_splitter.split_documents(documents)

            # vdb 구성
            embeddings = OpenAIEmbeddings()
            vectorstore = FAISS.from_documents(docs, embedding=embeddings)
            vectorstore.save_local("faiss-nj-rain")
            self.vectorstore = vectorstore

    def get_ai_response(self, history:list[dict]):
        template = """다음 지문에만 근거해서 질문에 답하세요:
    {context}

    질문: {question}
    """
        # vdb 로드
        retriever = self.vectorstore.as_retriever()
        # 체인 구성
        prompt = ChatPromptTemplate.from_template(template)
        model = ChatOpenAI()
        output_parser = StrOutputParser()

        setup_and_retrieval = RunnableParallel( # 여러개의 Runnable을 병렬적으로 실행
            {"context": retriever, "question": RunnablePassthrough()} # RunnablePassthrough는 값을 입력받아 그대로 전달하는 객체
        )
        chain = setup_and_retrieval | prompt | model | output_parser
        
        question = history[-1]['content']
        if isinstance(question, list):
            question = question[0]['text']
        else:
            question = question
        ans = chain.stream(question)
        for chunk in ans:
            if chunk:
                yield chunk

    def save_file(self, file_name:str):
        path = os.path.join(BASE_DIR, file_name)
  
        self.vectorstore.add_documents(path)
        

