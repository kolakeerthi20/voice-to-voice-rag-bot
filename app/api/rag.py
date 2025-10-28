from fastapi import APIRouter
from pydantic import BaseModel
from app.rag.pipeline import get_rag_answer, get_index_stats, add_documents_to_index
from typing import List, Dict, Any

router = APIRouter()

class RagRequest(BaseModel):
    query: str

class DocumentRequest(BaseModel):
    documents: List[Dict[str, Any]]

@router.post("/query")
async def query_rag(req: RagRequest):
    answer = await get_rag_answer(req.query)
    return {"answer": answer}

@router.post("/documents")
async def add_documents(req: DocumentRequest):
    add_documents_to_index(req.documents)
    return {"status": "documents added successfully"}

@router.get("/stats")
async def get_stats():
    stats = get_index_stats()
    return stats
