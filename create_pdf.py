from reportlab.pdfgen import canvas
from reportlab.lib.pagesizes import letter

# Create a simple test PDF
c = canvas.Canvas("sample.pdf", pagesize=letter)
c.setFont("Helvetica", 12)

# Page 1
c.drawString(100, 750, "PDF Vectorization Pipeline Assessment")
c.drawString(100, 730, "Nestack Technical Assessment")
c.drawString(100, 710, "")
c.drawString(100, 690, "This document describes a PDF vectorization pipeline built with LangChain.")
c.drawString(100, 670, "The pipeline consists of two main components:")
c.drawString(100, 650, "1. Ingestion: Loads PDF, splits text, generates embeddings")
c.drawString(100, 630, "2. Retrieval: Queries vector store via similarity search")
c.drawString(100, 610, "")
c.drawString(100, 590, "Key Technologies:")
c.drawString(100, 570, "- LangChain for document processing")
c.drawString(100, 550, "- OpenAI embeddings for semantic search")
c.drawString(100, 530, "- FastAPI for the HTTP endpoint")
c.drawString(100, 510, "- Chroma for vector storage")
c.showPage()

# Page 2
c.drawString(100, 750, "Implementation Details")
c.drawString(100, 730, "")
c.drawString(100, 710, "Text Splitting Strategy:")
c.drawString(100, 690, "- Chunk size: 1000 characters (~150-200 words)")
c.drawString(100, 670, "- Overlap: 200 characters (20% overlap)")
c.drawString(100, 650, "- Separators: Paragraph, line, space, character")
c.drawString(100, 630, "")
c.drawString(100, 610, "Why this approach?")
c.drawString(100, 590, "Balances context preservation with retrieval granularity.")
c.drawString(100, 570, "Overlap prevents breaking concepts across chunks.")
c.drawString(100, 550, "Separators respect document structure.")
c.showPage()

# Page 3
c.drawString(100, 750, "Retrieval Quality")
c.drawString(100, 730, "")
c.drawString(100, 710, "The retrieval endpoint uses similarity search to find relevant chunks.")
c.drawString(100, 690, "It directly calls the vector store without LLM post-processing.")
c.drawString(100, 670, "")
c.drawString(100, 650, "Response format:")
c.drawString(100, 630, "- chunk_text: The text content")
c.drawString(100, 610, "- page_number: Original page")
c.drawString(100, 590, "- score: Cosine similarity score (0-1)")
c.drawString(100, 570, "")
c.drawString(100, 550, "Example query: 'What is LangChain?'")
c.drawString(100, 530, "Returns chunks discussing LangChain with similarity scores.")
c.showPage()

c.save()
print("✓ Created sample.pdf")
