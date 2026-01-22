import json
import openai
from typing import List, Dict, Any
from backend.core.memory import memory_manager
from backend.core.config import OPENAI_API_KEY

openai.api_key = OPENAI_API_KEY

def common_chat_generator(messages: List[Dict[str, Any]], tools: List[Dict], available_functions: Dict):
    # 1. 메모리 최적화
    optimized_messages = memory_manager.optimize_history(messages)

    # 2. 1차 호출
    response = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=optimized_messages,
        tools=tools,
        tool_choice="auto",
        stream=False
    )
    response_msg = response.choices[0].message
    tool_calls = response_msg.tool_calls

    # 3. Tool 실행
    if tool_calls:
        optimized_messages.append(response_msg)
        
        for tool_call in tool_calls:
            function_name = tool_call.function.name
            
            if function_name in available_functions:
                function_to_call = available_functions[function_name]
                function_args = json.loads(tool_call.function.arguments)
                
                # 동적 인자 매핑
                tool_result = None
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
                elif function_name in ["search_knowledge_base", "query_llama_index"]:
                    tool_result = function_to_call(function_args.get("query"))
                    
                optimized_messages.append({
                    "tool_call_id": tool_call.id,
                    "role": "tool",
                    "name": function_name,
                    "content": tool_result,
                })

    # 4. 스트리밍 반환
    stream = openai.chat.completions.create(
        model="gpt-4o-mini",
        messages=optimized_messages,
        stream=True
    )

    for chunk in stream:
        if chunk.choices[0].delta.content:
            yield chunk.choices[0].delta.content