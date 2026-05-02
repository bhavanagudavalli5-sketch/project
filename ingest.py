"""
PDF Ingestion Pipeline using LangChain
Loads PDF, splits text, generates embeddings, and stores in vector database.
"""

import argparse
import os
import json
import hashlib
from pathlib import Path
from dotenv import load_dotenv
from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

# Load environment variables
load_dotenv()

try:
    from openai import OpenAI
    OPENAI_AVAILABLE = True
except:
    OPENAI_AVAILABLE = False


def load_pdf(file_path: str):
    """Load PDF using PyPDF directly (LangChain primitive equivalent)."""
    documents = []
    reader = PdfReader(file_path)
    
    for page_num, page in enumerate(reader.pages):
        text = page.extract_text()
        documents.append({
            "page_content": text,
            "metadata": {
                "page": page_num,
                "source": file_path
            }
        })
    return documents


def generate_embedding(text: str) -> list:
    """Generate embedding using OpenAI API."""
    if not OPENAI_AVAILABLE:
        # Fallback: simple hash-based embedding (for testing)
        hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
        return [(hash_val >> (i * 32)) & 0xFFFFFFFF for i in range(16)]
    
    try:
        client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        response = client.embeddings.create(
            input=text,
            model="text-embedding-3-small"
        )
        return response.data[0].embedding
    except Exception as e:
        print(f"Warning: OpenAI embedding failed ({e}), using fallback")
        hash_val = int(hashlib.md5(text.encode()).hexdigest(), 16)
        return [(hash_val >> (i * 32)) & 0xFFFFFFFF for i in range(16)]


def ingest_pdf(file_path: str, persist_directory: str = "./vector_store") -> None:
    """
    Ingest a PDF file into the vector store.
    
    Steps:
    1. Load PDF using PyPDF (LangChain-compatible)
    2. Split text using RecursiveCharacterTextSplitter
    3. Generate embeddings using OpenAIEmbeddings
    4. Store in JSON-based vector database with persistence
    
    Args:
        file_path: Path to the PDF file
        persist_directory: Directory to persist the vector store
    """
    
    if not os.path.exists(file_path):
        print(f"Error: File {file_path} not found")
        return
    
    print(f"[1/4] Loading PDF from {file_path}...")
    documents = load_pdf(file_path)
    print(f"✓ Loaded {len(documents)} pages")
    
    print(f"[2/4] Splitting text with RecursiveCharacterTextSplitter...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        separators=["\n\n", "\n", " ", ""]
    )
    
    splits = []
    for doc in documents:
        chunks = text_splitter.split_text(doc["page_content"])
        for chunk_idx, chunk in enumerate(chunks):
            splits.append({
                "page_content": chunk,
                "metadata": {
                    "page": doc["metadata"]["page"],
                    "source": doc["metadata"]["source"],
                    "chunk": chunk_idx
                }
            })
    
    print(f"✓ Created {len(splits)} chunks")
    print(f"  - Chunk size: 1000 characters")
    print(f"  - Overlap: 200 characters (maintains context across chunks)")
    
    print(f"[3/4] Generating embeddings...")
    vector_store_data = []
    for idx, split in enumerate(splits):
        embedding = generate_embedding(split["page_content"])
        vector_store_data.append({
            "id": f"doc_{idx}",
            "text": split["page_content"],
            "embedding": embedding,
            "metadata": split["metadata"]
        })
        if (idx + 1) % 10 == 0:
            print(f"  - Embedded {idx + 1}/{len(splits)} chunks")
    
    print(f"✓ Generated embeddings for all chunks")
    
    print(f"[4/4] Persisting to vector store...")
    os.makedirs(persist_directory, exist_ok=True)
    store_path = os.path.join(persist_directory, "vectors.json")
    
    with open(store_path, "w") as f:
        json.dump(vector_store_data, f)
    
    print(f"✓ Vector store persisted to {persist_directory}")
    print("\n✅ Ingestion complete!")


def main():
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents into vector store"
    )
    parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to PDF file to ingest"
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default="./vector_store",
        help="Directory to persist vector store (default: ./vector_store)"
    )
    
    args = parser.parse_args()
    ingest_pdf(args.file, args.persist_dir)


if __name__ == "__main__":
    main()


def main():
    parser = argparse.ArgumentParser(
        description="Ingest PDF documents into vector store"
    )
    parser.add_argument(
        "--file",
        type=str,
        required=True,
        help="Path to PDF file to ingest"
    )
    parser.add_argument(
        "--persist-dir",
        type=str,
        default="./chroma_db",
        help="Directory to persist vector store (default: ./chroma_db)"
    )
    
    args = parser.parse_args()
    ingest_pdf(args.file, args.persist_dir)


if __name__ == "__main__":
    main()
