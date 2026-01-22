from fastapi import FastAPI
from backend.routers import chat, management

app = FastAPI(title="AI Chatbot Backend", version="2.0")

# 라우터 등록
app.include_router(chat.router)
app.include_router(management.router)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("backend.main:app", host="0.0.0.0", port=8000, reload=True)