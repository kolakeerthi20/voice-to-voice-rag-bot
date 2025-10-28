import asyncio
from typing import List, Dict, Any
from app.core.config import settings
from app.rag.vector_store import VectorStore
from app.rag.gemini_client import GeminiClient

# Initialize components
vector_store = VectorStore(embedding_model=settings.EMBEDDING_MODEL)
gemini_client = GeminiClient(settings.GEMINI_API_KEY)

async def get_rag_answer(query: str) -> str:
    """Get RAG answer using vector search + Gemini"""
    try:
        # Search for relevant documents
        context_docs = vector_store.search(query, n_results=5)
        
        # Generate response with Gemini
        response = await gemini_client.generate_response(query, context_docs)
        
        return response
    except Exception as e:
        return f"Error processing query: {str(e)}"

async def get_rag_answer_streaming(query: str):
    """Get streaming RAG answer for voice output"""
    try:
        # Search for relevant documents
        context_docs = vector_store.search(query, n_results=5)
        
        # Generate streaming response with Gemini
        response = await gemini_client.generate_streaming_response(query, context_docs)
        
        return response
    except Exception as e:
        return f"Error processing query: {str(e)}"

def add_documents_to_index(documents: List[Dict[str, Any]]):
    """Add documents to the vector index"""
    vector_store.add_documents(documents)

def get_index_stats() -> Dict[str, Any]:
    """Get vector index statistics"""
    return vector_store.get_collection_stats()
