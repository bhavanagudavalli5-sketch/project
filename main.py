"""
FastAPI Retrieval Endpoint
Queries the vector store and returns similar documents without LLM processing.
"""

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
import os
import json
import hashlib
from dotenv import load_dotenv
import math

# Load environment variables
load_dotenv()

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except:
    OPENAI_AVAILABLE = False

app = FastAPI(
    title="PDF Retrieval API",
    description="Query PDF documents stored in vector database",
    version="1.0.0"
)

# Vector store cache
vector_store = None


def load_vector_store():
    """Load vector store from JSON file."""
    global vector_store
    
    store_path = "./vector_store/vectors.json"
    if not os.path.exists(store_path):
        raise HTTPException(
            status_code=500,
            detail="Vector store not found. Run ingest.py first."
        )
    
    with open(store_path, "r") as f:
        vector_store = json.load(f)
    
    return vector_store


def generate_embedding(text: str) -> list:
    """Generate embedding using OpenAI API or fallback."""
    if not OPENAI_AVAILABLE:
        hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
        return [(hash_val >> (i * 32)) & 0xFFFFFFFF for i in range(16)]
    
    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    except:
        hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
        return [(hash_val >> (i * 32)) & 0xFFFFFFFF for i in range(16)]


def cosine_similarity(vec1: list, vec2: list) -> float:
    """Calculate cosine similarity between two vectors."""
    dot_product = sum(a * b for a, b in zip(vec1, vec2))
    mag1 = math.sqrt(sum(a * a for a in vec1))
    mag2 = math.sqrt(sum(b * b for b in vec2))
    
    if mag1 == 0 or mag2 == 0:
        return 0.0
    
    return dot_product / (mag1 * mag2)


class QueryRequest(BaseModel):
    """Request body for similarity search."""
    query: str
    top_k: int = 5


class QueryResult(BaseModel):
    """Individual search result."""
    chunk_text: str
    page_number: int
    score: float


class QueryResponse(BaseModel):
    """Response containing search results."""
    results: list[QueryResult]
    query: str
    count: int


@app.get("/health")
def health_check():
    """Health check endpoint."""
    return {"status": "ok"}


@app.post("/query", response_model=QueryResponse)
def query_documents(request: QueryRequest):
    """
    Query the vector store and return similar documents.
    
    No LLM processing - returns raw chunks with similarity scores.
    
    Args:
        request: QueryRequest with query string and top_k
        
    Returns:
        QueryResponse with results, query, and count
    """
    
    if not request.query.strip():
        raise HTTPException(status_code=400, detail="Query cannot be empty")
    
    if request.top_k < 1:
        raise HTTPException(status_code=400, detail="top_k must be >= 1")
    
    try:
        store = load_vector_store()
        
        # Generate embedding for query
        query_embedding = generate_embedding(request.query)
        
        # Calculate similarity scores
        scored_results = []
        for item in store:
            similarity = cosine_similarity(query_embedding, item["embedding"])
            scored_results.append({
                "text": item["text"],
                "page": item["metadata"]["page"],
                "score": similarity
            })
        
        # Sort by score and get top_k
        scored_results.sort(key=lambda x: x["score"], reverse=True)
        top_results = scored_results[:request.top_k]
        
        # Format results
        formatted_results = [
            QueryResult(
                chunk_text=result["text"],
                page_number=result["page"],
                score=float(result["score"])
            )
            for result in top_results
        ]
        
        return QueryResponse(
            results=formatted_results,
            query=request.query,
            count=len(formatted_results)
        )
    
    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Query failed: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
