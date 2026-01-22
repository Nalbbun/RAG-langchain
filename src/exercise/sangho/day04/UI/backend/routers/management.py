from fastapi import APIRouter, UploadFile, File
from typing import List
from backend.rag.langchain_svc import process_upload_files, get_registered_files, clear_db
from backend.rag.llama_svc import process_llama_upload, clear_llama_db

router = APIRouter(tags=["Management"])

# --- LangChain ---
@router.post("/rag/upload")
async def upload_pdf(files: List[UploadFile] = File(...)):
    msgs = process_upload_files(files)
    return {"status": "completed", "details": msgs}

@router.get("/rag/files")
async def get_files():
    return {"files": get_registered_files()}

@router.delete("/rag/db")
async def delete_db():
    clear_db()
    return {"status": "cleared"}

# --- LlamaIndex ---
@router.post("/llama/upload")
async def upload_llama(files: List[UploadFile] = File(...)):
    msgs = process_llama_upload(files)
    return {"status": "completed", "details": msgs}

@router.delete("/llama/db")
async def delete_llama_db():
    clear_llama_db()
    return {"status": "cleared (LlamaIndex)"}