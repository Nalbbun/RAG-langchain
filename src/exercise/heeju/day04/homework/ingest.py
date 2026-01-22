from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_community.chat_models import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel, RunnablePassthrough


from llama_index.core import VectorStoreIndex, SimpleDirectoryReader
from llama_index.core import (
    VectorStoreIndex,
    SimpleDirectoryReader,
    StorageContext,
    load_index_from_storage,
)

import os
from pathlib import Path

# 현재 파일의 디렉토리 경로
CURRENT_DIR = Path(__file__).parent.resolve()

# 환경변수 로드
load_dotenv("/home/heeju/lecture/kosa-rag-2026-1st/.env")
PERSIST_DIR = CURRENT_DIR / "storage"

class RAG:
    def __init__(self, file_path=None):
        # file_path가 None이면 현재 파일과 같은 디렉토리의 data 폴더 사용
        if file_path is None:
            self.file_path = str(CURRENT_DIR / "data")
        else:
            # 상대 경로인 경우 현재 파일 기준으로 절대 경로 변환
            file_path = Path(file_path)
            if not file_path.is_absolute():
                self.file_path = str(CURRENT_DIR / file_path)
            else:
                self.file_path = str(file_path)
        self.vectorstore = None
        self.__init_vdb()

    def __init_vdb(self):
        if not os.path.exists(PERSIST_DIR):
            documents = SimpleDirectoryReader(self.file_path).load_data()
            index = VectorStoreIndex.from_documents(documents)
            index.storage_context.persist(persist_dir=str(PERSIST_DIR))
        else:
            storage_context = StorageContext.from_defaults(persist_dir=str(PERSIST_DIR))
            index = load_index_from_storage(storage_context)

        self.vectorstore = index


    def get_ai_response(self, history:list[dict]):
        print(history)
        # vdb 로드
        retriever = self.vectorstore.as_query_engine()

        
        question = history[-1]['content']
        if isinstance(question, list):
            question = question[0]['text']
        else:
            question = question
        return  retriever.query(question)
        

    # def save_file(self, file_name:str):
    #     path = os.path.join(BASE_DIR, file_name)
  
    #     self.vectorstore.add_documents(path)
        

