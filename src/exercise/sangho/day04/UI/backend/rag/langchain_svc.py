import os
import json
import shutil
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from backend.core.config import DB_PATH, TEMP_UPLOAD_DIR, embedding_model

# 전역 변수 (모듈 레벨)
global_vectorstore = None

def load_vectorstore():
    global global_vectorstore
    if os.path.exists(DB_PATH):
        try:
            global_vectorstore = FAISS.load_local(
                DB_PATH, embedding_model, allow_dangerous_deserialization=True
            )
            print(f"[System] LangChain DB 로드 완료: {global_vectorstore.index.ntotal} 청크")
        except Exception as e:
            print(f"[Error] DB 로드 실패: {e}")
            global_vectorstore = None
    else:
        global_vectorstore = None

# 초기 로드
load_vectorstore()

def search_knowledge_base(query: str):
    global global_vectorstore
    if global_vectorstore is None:
        load_vectorstore()
        if global_vectorstore is None:
            return json.dumps({"result": "저장된 지식베이스가 없습니다."})
    
    print(f"[Backend] RAG 검색 수행: {query}")
    try: 
        retriever = global_vectorstore.as_retriever(
            search_type="mmr", 
            search_kwargs={'k': 10, 'fetch_k': 30, 'lambda_mult': 0.6}
        )
        docs = retriever.invoke(query)
        
        results = [{"source": doc.metadata.get("source", "unknown"), "content": doc.page_content} for doc in docs]
        
        if not results:
            return json.dumps({"result": "문서에서 관련 내용을 찾을 수 없습니다."})
        return json.dumps(results, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"검색 중 오류 발생: {str(e)}"})

def get_registered_files():
    if global_vectorstore is None: return []
    unique_sources = set()
    try:
        for doc in global_vectorstore.docstore._dict.values():
            if "source" in doc.metadata:
                unique_sources.add(doc.metadata["source"])
    except: pass
    return list(unique_sources)

def process_upload_files(files):
    global global_vectorstore
    messages = []
    current_files = get_registered_files()

    for file in files:
        if file.filename in current_files:
            messages.append(f"Skip (중복): {file.filename}")
            continue
            
        file_path = os.path.join(TEMP_UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        try:
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            # 텍스트 검증
            if len("".join([d.page_content for d in docs])) < 50:
                messages.append(f"Fail (빈파일/이미지): {file.filename}")
                continue
                
            for doc in docs: doc.metadata["source"] = file.filename
            
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)
            
            if not splits:
                messages.append(f"Fail (청크없음): {file.filename}")
                continue

            if global_vectorstore is None:
                global_vectorstore = FAISS.from_documents(splits, embedding_model)
            else:
                global_vectorstore.add_documents(splits)
                
            messages.append(f"Success: {file.filename}")
        except Exception as e:
            messages.append(f"Error ({file.filename}): {str(e)}")
        finally:
            if os.path.exists(file_path): os.remove(file_path)

    if global_vectorstore:
        global_vectorstore.save_local(DB_PATH)
    
    return messages

def clear_db():
    global global_vectorstore
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    global_vectorstore = None