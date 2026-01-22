import os
from dotenv import load_dotenv
from llama_index.core import Settings
from llama_index.llms.openai import OpenAI
from llama_index.embeddings.openai import OpenAIEmbedding
from langchain_openai import OpenAIEmbeddings

# .env 로드
load_dotenv("/home/nalbbun/work/.env")

# API Keys
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
KAKAO_REST_API_KEY = os.getenv("KAKAO_REST_API_KEY")
KAKAO_SEARCH_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"

# 경로 설정
DB_PATH = "faiss-index-store"
LLAMA_DB_PATH = "llama-index-store"
TEMP_UPLOAD_DIR = "temp_files"
os.makedirs(TEMP_UPLOAD_DIR, exist_ok=True)

# [LlamaIndex 전역 설정]
Settings.llm = OpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY)
Settings.embed_model = OpenAIEmbedding(model="text-embedding-3-small", api_key=OPENAI_API_KEY)

# [LangChain 전역 설정]
embedding_model = OpenAIEmbeddings(model="text-embedding-3-small", openai_api_key=OPENAI_API_KEY)

# ================= Tool Definitions (JSON Schema) =================
LOCAL_TOOLS = [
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

from datetime import datetime
today_str = datetime.now().strftime("%Y%m%d")

STOCK_TOOLS = [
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

RAG_TOOLS = [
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

LLAMA_TOOLS = [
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