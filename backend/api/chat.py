from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
from backend.rag.faq_rag import answer_question

router = APIRouter()

class QueryRequest(BaseModel):
    question: str
    top_k: int = 5

@router.post("/api/ask")
def ask_question(req: QueryRequest):
    try:
        res = answer_question(req.question, req.top_k)
        return res
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
