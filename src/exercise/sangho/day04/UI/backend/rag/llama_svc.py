import os
import json
import shutil
from llama_index.core import VectorStoreIndex, SimpleDirectoryReader, StorageContext, load_index_from_storage
from backend.core.config import LLAMA_DB_PATH, TEMP_UPLOAD_DIR

global_llama_index = None

def load_llama_index_store():
    global global_llama_index
    if os.path.exists(LLAMA_DB_PATH):
        try:
            storage_context = StorageContext.from_defaults(persist_dir=LLAMA_DB_PATH)
            global_llama_index = load_index_from_storage(storage_context)
            print(f"[System] LlamaIndex 로드 완료")
        except Exception as e:
            print(f"[Error] LlamaIndex 로드 실패: {e}")
            global_llama_index = None
    else:
        global_llama_index = None

load_llama_index_store()

def query_llama_index(query: str):
    global global_llama_index
    if global_llama_index is None:
        return json.dumps({"result": "등록된 문서가 없습니다."})
    
    print(f"[Backend] LlamaIndex 검색 수행: {query}")
    try:
        query_engine = global_llama_index.as_query_engine(similarity_top_k=5)
        response = query_engine.query(query)
        return json.dumps({"result": str(response)}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"LlamaIndex 오류: {str(e)}"})

def process_llama_upload(files):
    global global_llama_index
    messages = []
    temp_file_paths = []
    
    for file in files:
        file_path = os.path.join(TEMP_UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        temp_file_paths.append(file_path)
    
    try:
        reader = SimpleDirectoryReader(input_files=temp_file_paths)
        documents = reader.load_data()
        
        if global_llama_index is None:
            global_llama_index = VectorStoreIndex.from_documents(documents)
        else:
            for doc in documents:
                global_llama_index.insert(doc)
        
        global_llama_index.storage_context.persist(persist_dir=LLAMA_DB_PATH)
        messages.append(f"Success: {len(files)} files processed.")
    except Exception as e:
        messages.append(f"Error: {str(e)}")
    finally:
        for p in temp_file_paths:
            if os.path.exists(p): os.remove(p)
            
    return messages

def clear_llama_db():
    global global_llama_index
    if os.path.exists(LLAMA_DB_PATH):
        shutil.rmtree(LLAMA_DB_PATH)
    global_llama_index = None