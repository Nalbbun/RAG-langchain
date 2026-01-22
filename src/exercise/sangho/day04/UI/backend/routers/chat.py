from fastapi import APIRouter
from fastapi.responses import StreamingResponse
from backend.models.schemas import ChatRequest
from backend.core.config import LOCAL_TOOLS, STOCK_TOOLS, RAG_TOOLS, LLAMA_TOOLS
from backend.services.tools_external import search_kakao_places, get_stock_analysis
from backend.rag.langchain_svc import search_knowledge_base
from backend.rag.llama_svc import query_llama_index
from backend.services.chat_generator import common_chat_generator

router = APIRouter(prefix="/chat", tags=["Chat"])

@router.post("/kakaoLocalchat")
async def chat_local(request: ChatRequest):
    funcs = {"search_kakao_places": search_kakao_places}
    return StreamingResponse(
        common_chat_generator(request.messages, LOCAL_TOOLS, funcs), 
        media_type="text/plain"
    )

@router.post("/krxstockChat")
async def chat_stock(request: ChatRequest):
    funcs = {"get_stock_analysis": get_stock_analysis}
    return StreamingResponse(
        common_chat_generator(request.messages, STOCK_TOOLS, funcs), 
        media_type="text/plain"
    )

@router.post("/pdfRagChat")
async def chat_rag(request: ChatRequest):
    funcs = {"search_knowledge_base": search_knowledge_base}
    return StreamingResponse(
        common_chat_generator(request.messages, RAG_TOOLS, funcs), 
        media_type="text/plain"
    )

@router.post("/llamaChat")
async def chat_llama(request: ChatRequest):
    funcs = {"query_llama_index": query_llama_index}
    return StreamingResponse(
        common_chat_generator(request.messages, LLAMA_TOOLS, funcs), 
        media_type="text/plain"
    )