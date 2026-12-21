
from pathlib import Path
from pymongo import MongoClient
import chromadb
from sentence_transformers import SentenceTransformer
import time

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "chroma_db"

print("Loading embedding model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to MongoDB
client = MongoClient("mongodb://localhost:27017/")
collection = client["CourseRAG"]["documents"]

# Read chunks from MongoDB
records = list(collection.find())

if not records:
    print("No documents found. Run Week 13 first.")
    client.close()
    raise SystemExit

documents = [record["content"] for record in records]
ids = [f"{record['filename']}_{record['chunk_number']}" for record in records]
metadatas = [
    {
        "filename": record["filename"],
        "chunk_number": record["chunk_number"]
    }
    for record in records
]

# Generate embeddings
print("Generating embeddings...")
embeddings = model.encode(documents).tolist()

# Create persistent ChromaDB collection
chroma_client = chromadb.PersistentClient(path=str(DB_PATH))

try:
    chroma_client.delete_collection("course_documents")
except Exception:
    pass

collection_chroma = chroma_client.create_collection(
    name="course_documents",
    metadata={"hnsw:space": "cosine"}
)

# Store documents and embeddings
collection_chroma.add(
    ids=ids,
    documents=documents,
    embeddings=embeddings,
    metadatas=metadatas
)

print("Documents stored in ChromaDB!")

# Similarity search and latency measurement
query = input("\nEnter your search query: ")

query_embedding = model.encode([query]).tolist()

start_time = time.perf_counter()

results = collection_chroma.query(
    query_embeddings=query_embedding,
    n_results=min(3, len(documents))
)

end_time = time.perf_counter()

print("\n===== SEARCH RESULTS =====")

for i, doc in enumerate(results["documents"][0]):
    print(f"\nResult {i + 1}:")
    print("Filename:", results["metadatas"][0][i]["filename"])
    print("Content:", doc)

latency = (end_time - start_time) * 1000

print(f"\nRetrieval Latency: {latency:.2f} ms")
print("Total Documents Indexed:", len(documents))

client.close()
print("\nWeek 14 completed!")
