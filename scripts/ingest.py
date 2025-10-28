#!/usr/bin/env python3
"""
Document ingestion CLI for RAG system
Supports PDF files and web URLs
"""

import argparse
import asyncio
import sys
import os
from pathlib import Path
from typing import List, Dict, Any
import requests
from bs4 import BeautifulSoup
import PyPDF2
import io

# Add the app directory to Python path
sys.path.append(str(Path(__file__).parent.parent))

from app.rag.pipeline import add_documents_to_index

def extract_text_from_pdf(pdf_path: str) -> str:
    """Extract text from PDF file"""
    try:
        with open(pdf_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            text = ""
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
        return text.strip()
    except Exception as e:
        print(f"Error reading PDF {pdf_path}: {e}")
        return ""

def extract_text_from_url(url: str) -> str:
    """Extract text from web URL"""
    try:
        headers = {
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
        }
        response = requests.get(url, headers=headers, timeout=30)
        response.raise_for_status()
        
        soup = BeautifulSoup(response.content, 'html.parser')
        
        # Remove script and style elements
        for script in soup(["script", "style"]):
            script.decompose()
        
        # Get text content
        text = soup.get_text()
        
        # Clean up whitespace
        lines = (line.strip() for line in text.splitlines())
        chunks = (phrase.strip() for line in lines for phrase in line.split("  "))
        text = ' '.join(chunk for chunk in chunks if chunk)
        
        return text.strip()
    except Exception as e:
        print(f"Error reading URL {url}: {e}")
        return ""

def create_document(content: str, source: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
    """Create a document object for indexing"""
    return {
        "content": content,
        "metadata": {
            "source": source,
            "type": "text",
            **(metadata or {})
        }
    }

def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 200) -> List[str]:
    """Split text into overlapping chunks"""
    if len(text) <= chunk_size:
        return [text]
    
    chunks = []
    start = 0
    
    while start < len(text):
        end = start + chunk_size
        
        # Try to break at sentence boundary
        if end < len(text):
            # Look for sentence endings within the last 100 characters
            search_start = max(start + chunk_size - 100, start)
            for i in range(end - 1, search_start - 1, -1):
                if text[i] in '.!?':
                    end = i + 1
                    break
        
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        
        start = end - overlap
        if start >= len(text):
            break
    
    return chunks

async def ingest_pdf(pdf_path: str, chunk_size: int = 1000):
    """Ingest a PDF file"""
    print(f"Processing PDF: {pdf_path}")
    
    text = extract_text_from_pdf(pdf_path)
    if not text:
        print(f"No text extracted from {pdf_path}")
        return
    
    chunks = chunk_text(text, chunk_size)
    documents = []
    
    for i, chunk in enumerate(chunks):
        doc = create_document(
            content=chunk,
            source=pdf_path,
            metadata={
                "chunk_id": i,
                "total_chunks": len(chunks),
                "file_type": "pdf"
            }
        )
        documents.append(doc)
    
    add_documents_to_index(documents)
    print(f"Added {len(documents)} chunks from {pdf_path}")

async def ingest_url(url: str, chunk_size: int = 1000):
    """Ingest a web URL"""
    print(f"Processing URL: {url}")
    
    text = extract_text_from_url(url)
    if not text:
        print(f"No text extracted from {url}")
        return
    
    chunks = chunk_text(text, chunk_size)
    documents = []
    
    for i, chunk in enumerate(chunks):
        doc = create_document(
            content=chunk,
            source=url,
            metadata={
                "chunk_id": i,
                "total_chunks": len(chunks),
                "file_type": "web"
            }
        )
        documents.append(doc)
    
    add_documents_to_index(documents)
    print(f"Added {len(documents)} chunks from {url}")

async def main():
    parser = argparse.ArgumentParser(description="Ingest documents into RAG system")
    parser.add_argument("--pdf", nargs="+", help="PDF files to ingest")
    parser.add_argument("--url", nargs="+", help="URLs to ingest")
    parser.add_argument("--chunk-size", type=int, default=1000, help="Text chunk size")
    
    args = parser.parse_args()
    
    if not args.pdf and not args.url:
        print("Please provide --pdf or --url arguments")
        return
    
    # Process PDFs
    if args.pdf:
        for pdf_path in args.pdf:
            if not os.path.exists(pdf_path):
                print(f"PDF file not found: {pdf_path}")
                continue
            await ingest_pdf(pdf_path, args.chunk_size)
    
    # Process URLs
    if args.url:
        for url in args.url:
            await ingest_url(url, args.chunk_size)
    
    print("Ingestion complete!")

if __name__ == "__main__":
    asyncio.run(main())
