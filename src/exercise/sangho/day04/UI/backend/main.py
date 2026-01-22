# backend/main.py (통합 수정본)

import os
import json
import shutil
import openai
import tiktoken
import requests
import pandas as pd
from pykrx import stock 
# import yfinance as yf 
from typing import List, Dict, Any, Optional
from fastapi import FastAPI, UploadFile, File, Form
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.responses import StreamingResponse

# [LangChain & FAISS 관련 임포트 추가]
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
# 1. 상단에 datetime 임포트 추가
from datetime import datetime, timedelta

# =================================================
# LlamaIndex 관련 임포트 추가
# =================================================
from llama_index.core import (
    VectorStoreIndex, 
    SimpleDirectoryReader, 
    StorageContext, 
    load_index_from_storage,
    Settings
)
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding

# =================================================
# 1. 환경 설정 
# =================================================
load_dotenv("/home/nalbbun/work/.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
KAKAO_REST_API_KEY = os.getenv("KAKAO_REST_API_KEY")
KAKAO_SEARCH_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"

# [LlamaIndex 전역 설정]
Settings.llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)

openai.api_key = OPENAI_API_KEY

app = FastAPI()

class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]

# [RAG 전역 설정]
DB_PATH = "faiss-index-store"
LLAMA_DB_PATH = "llama-index-store"    
TEMP_UPLOAD_DIR = "temp_files"
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

# LangChain 전역 변수
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small")
global_vectorstore = None

today_str = datetime.now().strftime("%Y%m%d")  
# =================================================
# 2. 메모리 매니저 
# =================================================
class ChatMemoryManager:
    def __init__(self, model="gpt-4o", max_tokens=3000):
        self.model = model
        self.max_tokens = max_tokens
        try:
            self.encoder = tiktoken.encoding_for_model(model)
        except KeyError:
            self.encoder = tiktoken.get_encoding("cl100k_base")

    def count_tokens(self, messages):
        num_tokens = 0
        for message in messages:
            num_tokens += 3
            for key, value in message.items():
                if isinstance(value, str):
                    num_tokens += len(self.encoder.encode(value))
        num_tokens += 3
        return num_tokens

    def _summarize_old_conversations(self, text_chunk):
        print(f"[Backend Memory] 토큰 초과({len(text_chunk)} chars)! 과거 대화 요약 실행 중...")
        try:
            response = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "너는 대화 요약 전문가야. 사용자가 찾았던 장소나 주식 종목, 분석 결과의 맥락을 잃지 않도록 3문장 이내로 핵심만 요약해."},
                    {"role": "user", "content": f"다음 대화를 요약해줘:\n{text_chunk}"}
                ],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[Memory Error] 요약 실패: {e}")
            return text_chunk

    def optimize_history(self, messages):
        current_tokens = self.count_tokens(messages)
        print(f"[Token Check] 현재: {current_tokens} / 제한: {self.max_tokens}")

        if current_tokens <= self.max_tokens:
            return messages

        system_msgs = [msg for msg in messages if msg["role"] == "system"]
        chat_msgs = [msg for msg in messages if msg["role"] != "system"]

        preserve_count = 5 
        if len(chat_msgs) <= preserve_count:
            return messages

        to_summarize_msgs = chat_msgs[:-preserve_count]
        recent_msgs = chat_msgs[-preserve_count:]

        text_block = ""
        for msg in to_summarize_msgs:
            content = msg.get('content') or "" 
            text_block += f"{msg['role']}: {content}\n"

        summary_text = self._summarize_old_conversations(text_block)

        new_messages = system_msgs + [
            {"role": "system", "content": f"[이전 대화 요약 내역]: {summary_text}"}
        ] + recent_msgs

        print(f"[Memory] 압축 완료. 토큰 변화: {current_tokens} -> {self.count_tokens(new_messages)}")
        return new_messages

memory_manager = ChatMemoryManager(max_tokens=4000)

# =================================================
# 3. 기능 구현 (Tools Implementation)
# =================================================

# [Tool 1] 카카오 로컬 검색
def search_kakao_places(query: str, category_group_code: str = ""):
    print(f"[Backend] 카카오 검색: {query}")
    headers = {"Authorization": f"KakaoAK {KAKAO_REST_API_KEY}"}
    params = {"query": query, "size": 5, "sort": "accuracy"}
    if category_group_code:
        params["category_group_code"] = category_group_code

    try:
        response = requests.get(KAKAO_SEARCH_URL, headers=headers, params=params, timeout=5)
        response.raise_for_status()
        data = response.json().get("documents", [])
        if not data: return json.dumps({"result": "검색 결과 없음"})
        
        simple_places = [
            {
                "name": p['place_name'],
                "category": p['category_name'],
                "phone": p['phone'],
                "url": p['place_url'],
                "address": p['road_address_name'] or p['address_name']
            } for p in data
        ]
        return json.dumps(simple_places, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": str(e)})

# [Tool 2] 주식 분석 (신규 추가 - 요청하신 로직 이식)
def get_stock_analysis(ticker: str, start_date: str, end_date: str):
    # 1. 종료일 기본값 (오늘)
    if not end_date:
        end_date = datetime.now().strftime("%Y%m%d")
    
    # 2. 시작일 처리 (여기가 핵심!)
    # 사용자가 시작일을 안 넣었거나, 시작일과 종료일이 같으면(하루만 조회 시)
    # 강제로 '7일 전' 데이터를 가져와서 흐름을 계산할 수 있게 만듭니다.
    if not start_date or start_date == end_date:
        end_dt = datetime.strptime(end_date, "%Y%m%d")
        start_date = (end_dt - timedelta(days=1)).strftime("%Y%m%d")
        print(f"[System] 단일 날짜 요청 감지 -> 기간 자동 확장: {start_date} ~ {end_date}")

    print(f"\n[Backend] 주식 데이터 분석: {ticker} ({start_date}~{end_date})") 
    
    try:
        # pykrx를 이용한 데이터 조회
        df = stock.get_market_ohlcv_by_date(
            fromdate=start_date, todate=end_date, ticker=ticker, adjusted=True
        )
        if df.empty:
            return json.dumps({"error": "해당 기간의 데이터가 없습니다."})

        # 수익률 및 MDD 계산 로직
        df["일간수익률"] = df["종가"].pct_change()
        df["누적수익률"] = (1 + df["일간수익률"]).cumprod() - 1
        cum = (1 + df["일간수익률"].fillna(0)).cumprod()
        peak = cum.cummax()
        mdd = (cum / peak).cummin() - 1

        result = {
            "ticker": ticker,
            "period": f"{start_date} ~ {end_date}",
            "start_price": int(df.iloc[0]["종가"]),
            "end_price": int(df.iloc[-1]["종가"]),
            "total_return_pct": round(df["누적수익률"].iloc[-1] * 100, 2),
            "mdd_pct": round(mdd.iloc[-1] * 100, 2),
            "recent_trend": df.tail(3)["종가"].astype(int).tolist()
        }
        return json.dumps(result, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"분석 중 오류 발생: {str(e)}"}) 

# -------------------------------------------------
#  RAG / PDF 지식베이스 관리 로직
# -------------------------------------------------
def load_vectorstore():
    """앱 시작 시 또는 필요 시 벡터 DB 로드"""
    global global_vectorstore
    if os.path.exists(DB_PATH):
        try:
            global_vectorstore = FAISS.load_local(
                DB_PATH, embedding_model, allow_dangerous_deserialization=True
            )
            print(f"[System] 벡터 DB 로드 완료: {global_vectorstore.index.ntotal} 청크")
        except Exception as e:
            print(f"[Error] DB 로드 실패: {e}")
            global_vectorstore = None
    else:
        global_vectorstore = None

# 초기 로드 실행
load_vectorstore()

def get_registered_files_logic():
    """현재 등록된 문서 목록 반환 (내부 로직)"""
    if global_vectorstore is None:
        return []
    unique_sources = set()
    try:
        for doc in global_vectorstore.docstore._dict.values():
            if "source" in doc.metadata:
                unique_sources.add(doc.metadata["source"])
    except Exception:
        pass
    return list(unique_sources)

# [Tool 3] 지식베이스 검색 (AI가 사용할 함수)
def search_knowledge_base(query: str):
    """
    사용자의 질문과 관련된 내용을 PDF 지식베이스에서 검색합니다.
    """
    global global_vectorstore
    if global_vectorstore is None:
        print("[System] 메모리에 DB가 없어 재로드를 시도합니다.")
        if os.path.exists(DB_PATH):
            global_vectorstore = FAISS.load_local(
                DB_PATH, embedding_model, allow_dangerous_deserialization=True
            )
        else:
            return json.dumps({"result": "저장된 지식베이스가 없습니다."})
    
    print(f"[Backend] RAG 검색 수행: {query}")

    try: 
        # 1. MMR 검색 사용: 다양성을 확보하여 여러 문서에서 내용을 긁어옵니다. 
        # 3. fetch_k=30: 후보군을 30개 뽑은 뒤 그중에서 다양한 10개를 추립니다.
        # k를 10으로 늘리고, MMR 알고리즘 적용
        retriever = global_vectorstore.as_retriever(
            search_type="mmr", 
            search_kwargs={'k': 10, 'fetch_k': 30, 'lambda_mult': 0.6}
        )
        docs = retriever.invoke(query)
        
        results = []
        for doc in docs:
            results.append({
                "source": doc.metadata.get("source", "unknown"),
                "content": doc.page_content
            })
        
        if not results:
            return json.dumps({"result": "관련된 내용을 문서에서 찾을 수 없습니다."})
            
        return json.dumps(results, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"검색 중 오류 발생: {str(e)}"})

# =================================================
# LlamaIndex 관리 로직
# =================================================
def load_llama_index_store():
    """앱 시작 시 LlamaIndex 스토리지 로드"""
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

# 초기 로드 실행
load_llama_index_store()

def query_llama_index(query: str):
    """
    [Tool] LlamaIndex 엔진을 사용하여 질문에 답변
    """
    global global_llama_index
    if global_llama_index is None:
        return json.dumps({"result": "등록된 문서가 없습니다."})
    
    print(f"[Backend] LlamaIndex 검색 수행: {query}")
    try:
        # 검색 엔진 생성 (similarity_top_k로 검색 문서 수 조절)
        query_engine = global_llama_index.as_query_engine(similarity_top_k=5)
        response = query_engine.query(query)
        return json.dumps({"result": str(response)}, ensure_ascii=False)
    except Exception as e:
        return json.dumps({"error": f"LlamaIndex 처리 중 오류: {str(e)}"})

def get_llama_files_logic():
    """LlamaIndex에 등록된 파일 목록 (간이 구현: 파일명 저장소를 따로 안만들었으므로 디렉토리 확인)"""
    # 실제 프로덕션에서는 메타데이터 DB 관리가 필요하지만, 여기선 저장된 docstore를 뒤지거나 해야 함.
    # 간단하게 LlamaIndex는 '로드됨' 상태만 반환하도록 처리하거나, 
    # 별도 json 파일로 관리하는 것이 좋음. 여기서는 생략하고 상태 메시지만 보냄.
    if global_llama_index:
        return ["LlamaIndex Storage Loaded (File list unavailable in simple mode)"]
    return []

# =================================================
# 4. Tool Definitions (JSON Schema)
# =================================================

# 카카오용 도구 정의
local_tools = [
    {
        "type": "function",
        "function": {
            "name": "search_kakao_places",
            "description": "지역명과 키워드를 이용해 장소(식당, 카페 등) 정보를 검색합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "검색할 전체 키워드 (예: '판교 한식', '강남역 조용한 카페')"
                    },
                    "category_group_code": {
                        "type": "string",
                        "description": "업종 코드. 다음 중 하나 선택: FD6(음식점), CE7(카페), MT1(마트), CS2(편의점), HP8(병원), PM9(약국). 해당 없으면 빈 문자열.",
                        "enum": ["FD6", "CE7", "MT1", "CS2", "HP8", "PM9", ""]
                    }
                },
                "required": ["query"]
            }
        }
    }
]


# 주식용 도구 정의 (신규 추가)
stock_tools = [
    {
        "type": "function",
        "function": {
            "name": "get_stock_analysis",
            "description": "주식 종목 코드와 기간을 입력받아 주가 흐름, 수익률, MDD 등을 분석한 데이터를 반환합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "ticker": {"type": "string", "description": "종목 코드 6자리 (예: 005930). 사용자가 종목명만 말하면 AI가 코드를 추론해서 넣어야 함."},
                    "start_date": {"type": "string", "description": f"YYYYMMDD 형식 시작일. 오늘 날짜는 '{today_str}'입니다. 사용자가 날짜를 말하지 않으면 이 값을 넣으세요. "},
                    "end_date": {"type": "string", "description": f"YYYYMMDD 형식 종료일. 오늘 날짜는 '{today_str}'입니다. 사용자가 날짜를 말하지 않으면 이 값을 넣으세요."}
                },
                "required": ["ticker"]
            }
        }
    }
] 

rag_tools = [
    {
        "type": "function",
        "function": {
            "name": "search_knowledge_base",
            "description": "업로드된 PDF 문서들의 내용 중에서 사용자의 질문과 관련된 정보를 검색합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "문서에서 찾고자 하는 핵심 질문이나 키워드"
                    }
                },
                "required": ["query"]
            }
        }
    }
]

# LlamaIndex 도구 정의
llama_tools = [
    {
        "type": "function",
        "function": {
            "name": "query_llama_index",
            "description": "LlamaIndex로 처리된 PDF 및 TXT 문서 지식베이스에서 사용자의 질문에 대한 답변을 검색합니다.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string", 
                        "description": "문서 내용을 바탕으로 답을 얻고자 하는 질문"
                    }
                },
                "required": ["query"]
            }
        }
    }
]
# =================================================
# 5. 공용 Chat Generator (핵심 로직 통합)
# =================================================
def common_chat_generator(messages: List[Dict[str, Any]], tools: List[Dict], available_functions: Dict):
    """
    모든 챗봇 엔드포인트가 공유하는 핵심 제너레이터입니다.
    사용할 tools와 함수 목록을 인자로 받아 유연하게 동작합니다.
    """
    # 1) 메모리 압축
    optimized_messages = memory_manager.optimize_history(messages)

    # 2) 1차 호출
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=optimized_messages,
        tools=tools,
        tool_choice="auto",
        stream=False
    )
    response_msg = response.choices[0].message
    tool_calls = response_msg.tool_calls

    # 3) Tool 실행
    if tool_calls:
        optimized_messages.append(response_msg)
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            
            # 보안을 위해 available_functions에 있는 함수만 실행
            if function_name in available_functions:
                function_to_call = available_functions[function_name]
                function_args = json.loads(tool_call.function.arguments)
                
                # 동적 인자 전달
                if function_name == "search_kakao_places":
                    tool_result = function_to_call(
                        query=function_args.get("query"),
                        category_group_code=function_args.get("category_group_code", "")
                    )
                elif function_name == "get_stock_analysis":
                    tool_result = function_to_call(
                        ticker=function_args.get("ticker"),
                        start_date=function_args.get("start_date"),
                        end_date=function_args.get("end_date")
                    )
                elif function_name == "search_knowledge_base": 
                    tool_result = function_to_call(
                        function_args.get("query")
                    ) 
                elif function_name == "query_llama_index":
                    tool_result = function_to_call(function_args.get("query"))   
                    
                optimized_messages.append({
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": tool_result,
                })

    # 4) 최종 답변 스트리밍
    stream = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=optimized_messages,
        stream=True
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content

# =================================================
# 6. Endpoints (분리)
# =================================================

##############################################################
# [Endpoint 1] 카카오 로컬 검색 (기존 유지)
@app.post("/chat/kakaoLocalchat")
async def chat_endpoint_local(request: ChatRequest):
    funcs = {"search_kakao_places": search_kakao_places}
    return StreamingResponse(
        common_chat_generator(request.messages, local_tools, funcs), 
        media_type="text/plain"
    )

##############################################################
# [Endpoint 2] KRX 주식 분석 (신규 추가)
@app.post("/chat/krxstockChat")
async def chat_endpoint_stock(request: ChatRequest):
    funcs = {"get_stock_analysis": get_stock_analysis}
    return StreamingResponse(
        common_chat_generator(request.messages, stock_tools, funcs), 
        media_type="text/plain"
    )


##############################################################
# RAG Chat & Management
# -------------------------------------------------
# 1. RAG 챗봇 엔드포인트
@app.post("/chat/pdfRagChat")
async def chat_endpoint_rag(request: ChatRequest):
    funcs = {"search_knowledge_base": search_knowledge_base}
    return StreamingResponse(
        common_chat_generator(request.messages, rag_tools, funcs), 
        media_type="text/plain"
    )

# 2. 파일 업로드 엔드포인트
@app.post("/rag/upload")
async def upload_pdf(files: List[UploadFile] = File(...)):
    global global_vectorstore
    
    saved_files = []
    messages = []
    
    current_files = get_registered_files_logic()

    for file in files:
        if file.filename in current_files:
            messages.append(f"Skip (중복): {file.filename}")
            continue
            
        # 임시 파일 저장
        file_path = os.path.join(TEMP_UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
            
        # PDF 로드 및 처리
        try:
            loader = PyPDFLoader(file_path)
            docs = loader.load()
            
            # 이미지/빈 문서 체크
            full_text = "".join([d.page_content for d in docs])
            if len(full_text) < 50:
                messages.append(f"Fail (이미지/빈파일): {file.filename}")
                os.remove(file_path)
                continue
                
            for doc in docs:
                doc.metadata["source"] = file.filename
                
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
            splits = text_splitter.split_documents(docs)
            splits = [s for s in splits if len(s.page_content.strip()) > 0]
            
            if not splits:
                messages.append(f"Fail (청크 없음): {file.filename}")
                continue

            # 벡터 DB 추가
            if global_vectorstore is None:
                global_vectorstore = FAISS.from_documents(splits, embedding_model)
            else:
                global_vectorstore.add_documents(splits)
                
            messages.append(f"Success: {file.filename} ({len(splits)} chunks)")
            
        except Exception as e:
            messages.append(f"Error ({file.filename}): {str(e)}")
        finally:
            # 임시 파일 삭제
            if os.path.exists(file_path):
                os.remove(file_path)

    # 변경사항 저장
    if global_vectorstore:
        global_vectorstore.save_local(DB_PATH)
        
    return {"status": "completed", "details": messages}

# 3. 파일 목록 조회
@app.get("/rag/files")
async def get_files():
    return {"files": get_registered_files_logic()}

# 4. DB 초기화
@app.delete("/rag/db")
async def clear_database():
    global global_vectorstore
    if os.path.exists(DB_PATH):
        shutil.rmtree(DB_PATH)
    global_vectorstore = None
    return {"status": "cleared"}

##############################################################
#  LlamaIndex 챗봇 엔드포인트
#
@app.post("/chat/llamaChat")
async def chat_endpoint_llama(request: ChatRequest):
    funcs = {"query_llama_index": query_llama_index}
    return StreamingResponse(
        common_chat_generator(request.messages, llama_tools, funcs), 
        media_type="text/plain"
    )

# [NEW] LlamaIndex 파일 업로드 (PDF & TXT)
@app.post("/llama/upload")
async def upload_llama_files(files: List[UploadFile] = File(...)):
    global global_llama_index
    
    saved_files = []
    messages = []

    # 1. 임시 파일 저장
    temp_file_paths = []
    for file in files:
        file_path = os.path.join(TEMP_UPLOAD_DIR, file.filename)
        with open(file_path, "wb") as buffer:
            shutil.copyfileobj(file.file, buffer)
        temp_file_paths.append(file_path)
        saved_files.append(file.filename)
    
    try:
        # 2. SimpleDirectoryReader로 로드 (PDF, TXT 자동 지원)
        # input_files 인자를 쓰면 특정 파일 리스트만 로드 가능
        reader = SimpleDirectoryReader(input_files=temp_file_paths)
        documents = reader.load_data()
        
        # 3. 인덱스 생성 또는 업데이트
        if global_llama_index is None:
            global_llama_index = VectorStoreIndex.from_documents(documents)
        else:
            # 기존 인덱스에 문서 추가
            for doc in documents:
                global_llama_index.insert(doc)
        
        # 4. 저장소에 Persist
        global_llama_index.storage_context.persist(persist_dir=LLAMA_DB_PATH)
        
        messages.append(f"Success: {len(saved_files)} files processed via LlamaIndex.")
        
    except Exception as e:
        messages.append(f"Error: {str(e)}")
    finally:
        # 임시 파일 삭제
        for p in temp_file_paths:
            if os.path.exists(p):
                os.remove(p)
                
    return {"status": "completed", "details": messages}

# [NEW] LlamaIndex DB 초기화
@app.delete("/llama/db")
async def clear_llama_database():
    global global_llama_index
    if os.path.exists(LLAMA_DB_PATH):
        shutil.rmtree(LLAMA_DB_PATH)
    global_llama_index = None
    return {"status": "cleared (LlamaIndex)"}