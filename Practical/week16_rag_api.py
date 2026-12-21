
from pathlib import Path
import chromadb
from sentence_transformers import SentenceTransformer
from fastapi import FastAPI
from pydantic import BaseModel

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "chroma_db"

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
collection = chroma_client.get_collection("course_documents")

# Create FastAPI application
app = FastAPI(title="Course RAG API")

# Request format
class Question(BaseModel):
    query: str

@app.get("/")
def home():
    return {"message": "Course RAG API is running"}

@app.post("/ask")
def ask_question(question: Question):

    # Convert question into embedding
    query_embedding = model.encode([question.query]).tolist()

    # Retrieve relevant documents
    results = collection.query(
        query_embeddings=query_embedding,
        n_results=3
    )

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]

    # Construct context
    context = "\n\n".join(documents)

    # Generate a grounded extractive answer
    # This returns relevant retrieved text rather than
    # using a separate generative language model.
    if not context.strip():
        answer = "No relevant information found."
    else:
        answer = context

    # Prepare source citations
    citations = [
        {
            "filename": metadata["filename"],
            "chunk_number": metadata["chunk_number"]
        }
        for metadata in metadatas
    ]

    return {
        "question": question.query,
        "answer": answer,
        "context": context,
        "citations": citations
    }
