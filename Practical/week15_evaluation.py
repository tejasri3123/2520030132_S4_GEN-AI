
from pathlib import Path
from pymongo import MongoClient
from sentence_transformers import SentenceTransformer
import chromadb

BASE_DIR = Path(__file__).parent
DB_PATH = BASE_DIR / "chroma_db"

print("Loading model...")
model = SentenceTransformer("all-MiniLM-L6-v2")

# Connect to ChromaDB
chroma_client = chromadb.PersistentClient(path=str(DB_PATH))
collection = chroma_client.get_collection("course_documents")

# Test queries and their expected relevant documents
test_data = [
    {
        "query": "What is retrieval augmented generation?",
        "relevant_file": "rag_basics.txt"
    },
    {
        "query": "What is BM25 and TF-IDF?",
        "relevant_file": "information_retrieval.txt"
    },
    {
        "query": "What are sentence transformers?",
        "relevant_file": "transformers.txt"
    }
]

def evaluate_retrieval(k):
    hits = 0
    reciprocal_ranks = []

    for item in test_data:
        query_embedding = model.encode([item["query"]]).tolist()

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=k
        )

        filenames = [
            metadata["filename"]
            for metadata in results["metadatas"][0]
        ]

        relevant_file = item["relevant_file"]

        if relevant_file in filenames:
            hits += 1
            rank = filenames.index(relevant_file) + 1
            reciprocal_ranks.append(1 / rank)
        else:
            reciprocal_ranks.append(0)

    hit_rate = hits / len(test_data)
    mrr = sum(reciprocal_ranks) / len(test_data)

    return hit_rate, mrr


print("\n===== WEEK 15: RETRIEVAL EVALUATION =====")

for k in [1, 2, 3, 5]:
    hit_rate, mrr = evaluate_retrieval(
        min(k, collection.count())
    )

    print(f"\nk = {k}")
    print(f"Hit Rate@{k}: {hit_rate:.2f}")
    print(f"MRR: {mrr:.2f}")

print("\nEvaluation completed!")
