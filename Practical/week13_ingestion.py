
from pathlib import Path
import re
from pymongo import MongoClient

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

# MongoDB connection
client = MongoClient("mongodb://localhost:27017/")
db = client["CourseRAG"]
collection = db["documents"]

def clean_text(text):
    text = re.sub(r"\s+", " ", text)
    return text.strip()

def create_chunks(text, chunk_size=100, overlap=20):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)

        start += chunk_size - overlap

    return chunks

def ingest_documents():
    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")
        cleaned_text = clean_text(text)

        chunks = create_chunks(cleaned_text)

        documents = []

        for index, chunk in enumerate(chunks):
            documents.append({
                "filename": file_path.name,
                "chunk_number": index + 1,
                "content": chunk
            })

        if documents:
            collection.delete_many({"filename": file_path.name})
            collection.insert_many(documents)

        print(f"{file_path.name}: {len(chunks)} chunks created")

    print("\nDocument ingestion completed!")

if __name__ == "__main__":
    ingest_documents()
    client.close()

