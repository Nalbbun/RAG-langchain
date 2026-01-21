# backend/main.py (통합 수정본)

import os
import json
import openai
import tiktoken
import requests
import pandas as pd
from pykrx import stock 
import yfinance as yf
from typing import List, Dict, Any, Optional
from fastapi import FastAPI
from pydantic import BaseModel
from dotenv import load_dotenv
from fastapi.responses import StreamingResponse

# =================================================
# 1. 환경 설정 
# =================================================
load_dotenv("/home/nalbbun/work/.env")

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
KAKAO_REST_API_KEY = os.getenv("KAKAO_REST_API_KEY")
KAKAO_SEARCH_URL = "https://dapi.kakao.com/v2/local/search/keyword.json"

openai.api_key = OPENAI_API_KEY

app = FastAPI()

class ChatRequest(BaseModel):
    messages: List[Dict[str, Any]]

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
                    "start_date": {"type": "string", "description": "YYYYMMDD 형식의 시작일"},
                    "end_date": {"type": "string", "description": "YYYYMMDD 형식의 종료일"}
                },
                "required": ["ticker", "start_date", "end_date"]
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

# [Endpoint 1] 카카오 로컬 검색 (기존 유지)
@app.post("/chat/kakaoLocalchat")
async def chat_endpoint_local(request: ChatRequest):
    funcs = {"search_kakao_places": search_kakao_places}
    return StreamingResponse(
        common_chat_generator(request.messages, local_tools, funcs), 
        media_type="text/plain"
    )

# [Endpoint 2] KRX 주식 분석 (신규 추가)
@app.post("/chat/krxstockChat")
async def chat_endpoint_stock(request: ChatRequest):
    funcs = {"get_stock_analysis": get_stock_analysis}
    return StreamingResponse(
        common_chat_generator(request.messages, stock_tools, funcs), 
        media_type="text/plain"
    )