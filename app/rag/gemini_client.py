import google.generativeai as genai
from typing import List, Dict, Any
import asyncio
import httpx
from app.core.config import settings

class GeminiClient:
    def __init__(self, api_key: str):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel('gemini-2.0-flash')
    
    async def generate_response(self, query: str, context_docs: List[Dict[str, Any]]) -> str:
        """Generate response using Gemini with RAG context"""
        
        # Format context from retrieved documents
        context = "\n\n".join([
            f"Document {i+1}:\n{doc['content']}\n---"
            for i, doc in enumerate(context_docs)
        ])
        
        # Create prompt with context
        prompt = f"""Based on the following context documents, please answer the user's question. 
        If the answer cannot be found in the context, please say so clearly.

        Context Documents:
        {context}

        User Question: {query}

        Please provide a comprehensive and accurate answer based on the context provided."""
        
        try:
            # Generate response
            response = await asyncio.to_thread(
                self.model.generate_content, prompt
            )
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"
    
    async def generate_streaming_response(self, query: str, context_docs: List[Dict[str, Any]]):
        """Generate streaming response for real-time voice output"""
        context = "\n\n".join([
            f"Document {i+1}:\n{doc['content']}\n---"
            for i, doc in enumerate(context_docs)
        ])
        
        prompt = f"""Based on the following context documents, please answer the user's question in a conversational, natural way suitable for voice output. 
        Keep responses concise but informative. If the answer cannot be found in the context, please say so clearly.

        Context Documents:
        {context}

        User Question: {query}

        Please provide a natural, conversational answer suitable for voice output."""
        
        try:
            # For now, return the full response (streaming can be added later)
            response = await asyncio.to_thread(
                self.model.generate_content, prompt
            )
            return response.text
        except Exception as e:
            return f"Error generating response: {str(e)}"
