"""
Document ingestion and processing module.
Handles PDF extraction, text processing, and document storage.
"""

from pypdf import PdfReader
from typing import List, Dict
import os
from pathlib import Path


class DocumentProcessor:
    """
    Processes documents (PDFs) and extracts text content.
    Component: Document Loader & Parser
    """
    
    def __init__(self):
        self.documents = []
        self.metadata = {}
    
    def load_pdf(self, file_path: str) -> List[Dict[str, str]]:
        """
        Load and extract text from PDF files.
        
        Args:
            file_path: Path to the PDF file
            
        Returns:
            List of documents with text content and metadata
        """
        try:
            reader = PdfReader(file_path)
            documents = []
            
            for page_num, page in enumerate(reader.pages):
                text = page.extract_text()
                doc = {
                    "content": text,
                    "page": page_num + 1,
                    "source": file_path,
                    "metadata": {
                        "total_pages": len(reader.pages),
                        "author": reader.metadata.get("/Author", "Unknown"),
                        "title": reader.metadata.get("/Title", "Unknown")
                    }
                }
                documents.append(doc)
            
            self.documents.extend(documents)
            return documents
            
        except Exception as e:
            print(f"Error processing PDF: {e}")
            return []
    
    def chunk_text(self, text: str, chunk_size: int = 500) -> List[str]:
        """
        Split text into chunks for processing.
        
        Args:
            text: Input text to chunk
            chunk_size: Size of each chunk
            
        Returns:
            List of text chunks
        """
        words = text.split()
        chunks = []
        current_chunk = []
        
        for word in words:
            current_chunk.append(word)
            if len(" ".join(current_chunk)) >= chunk_size:
                chunks.append(" ".join(current_chunk))
                current_chunk = []
        
        if current_chunk:
            chunks.append(" ".join(current_chunk))
        
        return chunks
    
    def process_documents(self, directory: str = "./documents") -> List[Dict]:
        """
        Process all PDF documents in a directory.
        
        Args:
            directory: Directory containing PDF files
            
        Returns:
            Processed documents ready for embedding
        """
        processed_docs = []
        
        if not os.path.exists(directory):
            print(f"Directory {directory} not found")
            return processed_docs
        
        for file in Path(directory).glob("*.pdf"):
            docs = self.load_pdf(str(file))
            
            for doc in docs:
                chunks = self.chunk_text(doc["content"])
                for chunk_idx, chunk in enumerate(chunks):
                    processed_doc = {
                        "id": f"{doc['source']}_page_{doc['page']}_chunk_{chunk_idx}",
                        "content": chunk,
                        "page": doc["page"],
                        "source": doc["source"],
                        "metadata": doc["metadata"]
                    }
                    processed_docs.append(processed_doc)
        
        return processed_docs


class DocumentStore:
    """
    Simple in-memory document storage.
    Component: Vector Store (simplified for 32-bit Python)
    """
    
    def __init__(self):
        self.store = {}
        self.index = []
    
    def add_documents(self, documents: List[Dict]) -> None:
        """Store documents in memory."""
        for doc in documents:
            self.store[doc["id"]] = doc
            self.index.append(doc["id"])
    
    def retrieve_documents(self, query: str, limit: int = 5) -> List[Dict]:
        """
        Simple keyword-based document retrieval.
        
        Args:
            query: Search query
            limit: Number of results to return
            
        Returns:
            List of matching documents
        """
        query_words = set(query.lower().split())
        scored_docs = []
        
        for doc_id in self.index:
            doc = self.store[doc_id]
            content_words = set(doc["content"].lower().split())
            
            # Calculate match score
            matches = len(query_words.intersection(content_words))
            if matches > 0:
                scored_docs.append((doc, matches))
        
        # Sort by score and return top results
        scored_docs.sort(key=lambda x: x[1], reverse=True)
        return [doc for doc, score in scored_docs[:limit]]
    
    def get_all_documents(self) -> List[Dict]:
        """Retrieve all documents from store."""
        return [self.store[doc_id] for doc_id in self.index]


if __name__ == "__main__":
    # Example usage
    processor = DocumentProcessor()
    store = DocumentStore()
    
    print("Document Ingestion System Ready")
