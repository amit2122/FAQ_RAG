# backend/main.py
from fastapi import FastAPI
from backend.api.chat import router as chat_router

app = FastAPI(title="Local RAG API")

app.include_router(chat_router)

@app.get("/")
def root():
    return {"message": "RAG Question Answering API is running!"}
