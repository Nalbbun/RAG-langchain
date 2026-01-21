# backend/main.py (수정본)

import os
import json
import openai
import tiktoken
import requests
from typing import List, Dict, Any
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
# 2. 메모리 매니저 (요약 로직 복원됨)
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
        """메시지 리스트의 총 토큰 수 계산"""
        num_tokens = 0
        tokens_per_message = 3
        for message in messages:
            num_tokens += tokens_per_message
            for key, value in message.items():
                if isinstance(value, str):
                    num_tokens += len(self.encoder.encode(value))
        num_tokens += 3
        return num_tokens

    def _summarize_old_conversations(self, text_chunk):
        """(내부 함수) 오래된 대화 내용을 LLM을 통해 요약"""
        print(f"[Backend Memory] 토큰 초과({len(text_chunk)} chars)! 과거 대화 요약 실행 중...")
        try:
            response = openai.chat.completions.create(
                model="gpt-4o-mini", # 요약은 가볍고 빠른 모델 사용
                messages=[
                    {"role": "system", "content": "너는 대화 요약 전문가야. 사용자가 찾았던 장소나 선호도(음식 종류, 지역 등)의 맥락을 잃지 않도록 3문장 이내로 핵심만 요약해."},
                    {"role": "user", "content": f"다음 대화를 요약해줘:\n{text_chunk}"}
                ],
                temperature=0.3
            )
            return response.choices[0].message.content
        except Exception as e:
            print(f"[Memory Error] 요약 실패: {e}")
            return text_chunk # 실패 시 원본 반환

    def optimize_history(self, messages):
        """토큰 제한 확인 및 압축 실행"""
        current_tokens = self.count_tokens(messages)
        print(f"[Token Check] 현재: {current_tokens} / 제한: {self.max_tokens}")

        # 1. 여유가 있으면 그대로 반환
        if current_tokens <= self.max_tokens:
            return messages

        # 2. 압축 로직 시작
        # System 메시지는 보존해야 함
        system_msgs = [msg for msg in messages if msg["role"] == "system"]
        chat_msgs = [msg for msg in messages if msg["role"] != "system"]

        # 최근 N개(예: 5개) 대화는 그대로 유지 (단기 기억)
        preserve_count = 5 
        if len(chat_msgs) <= preserve_count:
            return messages # 압축할 만큼 대화가 쌓이지 않음

        # 요약 대상(과거) vs 유지 대상(최신) 분리
        to_summarize_msgs = chat_msgs[:-preserve_count]
        recent_msgs = chat_msgs[-preserve_count:]

        # 요약 대상 메시지들을 텍스트 블록으로 변환
        text_block = ""
        for msg in to_summarize_msgs:
            content = msg.get('content') or "" 
            text_block += f"{msg['role']}: {content}\n"

        # LLM을 이용해 요약문 생성
        summary_text = self._summarize_old_conversations(text_block)

        # 3. 새로운 메시지 구조 조립
        # [System] + [System(요약본)] + [최신 대화 5개]
        new_messages = system_msgs + [
            {"role": "system", "content": f"[이전 대화 요약 내역]: {summary_text}"}
        ] + recent_msgs

        print(f"[Memory] 압축 완료. 토큰 변화: {current_tokens} -> {self.count_tokens(new_messages)}")
        return new_messages

# 인스턴스 생성
memory_manager = ChatMemoryManager(max_tokens=4000)

# =================================================
# 3. 카카오 검색 및 Tools 
# =================================================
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
tools = [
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
# =================================================
# 4. Chat Generator & Endpoint
# =================================================
def chat_generator(messages: List[Dict[str, Any]]):
    # 1) 메모리 압축 수행 (Token 초과 시 LLM 요약 실행)
    optimized_messages = memory_manager.optimize_history(messages)

    # 2) 1차 호출 (Tool 확인)
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=optimized_messages,
        tools=tools,
        tool_choice="auto",
        stream=False
    )
    response_msg = response.choices[0].message
    tool_calls = response_msg.tool_calls

    if tool_calls:
        optimized_messages.append(response_msg)
        available_functions = {"search_kakao_places": search_kakao_places}
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            function_args = json.loads(tool_call.function.arguments)
            tool_result = available_functions[function_name](
                query=function_args.get("query"),
                category_group_code=function_args.get("category_group_code", "")
            )
            optimized_messages.append({
                "tool_call_id": tool_call.id,
                "role": "tool",
                "name": function_name,
                "content": tool_result,
            })

    stream = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=optimized_messages,
        stream=True
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content

@app.post("/kakaoLocalchat")
async def chat_endpoint(request: ChatRequest):
    return StreamingResponse(chat_generator(request.messages), media_type="text/plain")