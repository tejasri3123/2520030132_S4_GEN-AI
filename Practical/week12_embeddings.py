
import numpy as np
from pathlib import Path

from sentence_transformers import SentenceTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
from rank_bm25 import BM25Okapi

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"

MODEL_NAME = "all-MiniLM-L6-v2"

print("Loading Sentence Transformer model...")
model = SentenceTransformer(MODEL_NAME)


def load_documents():
    documents = []

    for file_path in DATA_DIR.glob("*.txt"):
        text = file_path.read_text(encoding="utf-8")

        documents.append({
            "source": file_path.name,
            "text": text
        })

    return documents


def experiment_1_compare_search():

    documents = load_documents()

    if not documents:
        print("No course materials found in data folder.")
        return

    texts = [doc["text"] for doc in documents]
    names = [doc["source"] for doc in documents]

    query = input("\nEnter a course-material query: ").strip()

    if not query:
        print("Please enter a query.")
        return

    # 1. Sentence Transformers
    doc_vectors = model.encode(
        texts,
        normalize_embeddings=True
    )

    query_vector = model.encode(
        [query],
        normalize_embeddings=True
    )

    embedding_scores = np.dot(doc_vectors, query_vector[0])

    # 2. TF-IDF
    vectorizer = TfidfVectorizer()

    tfidf_matrix = vectorizer.fit_transform(texts)
    tfidf_query = vectorizer.transform([query])

    tfidf_scores = cosine_similarity(
        tfidf_query,
        tfidf_matrix
    )[0]

    # 3. BM25
    tokenized_docs = [
        text.lower().split()
        for text in texts
    ]

    bm25 = BM25Okapi(tokenized_docs)

    bm25_scores = bm25.get_scores(
        query.lower().split()
    )

    results = [
        ("Sentence Transformers", embedding_scores),
        ("TF-IDF", tfidf_scores),
        ("BM25", bm25_scores)
    ]

    # Display results
    for method, scores in results:

        print(f"\n========== {method} RESULTS ==========")

        ranked_indices = np.argsort(scores)[::-1][:3]

        for index in ranked_indices:
            print(
                f"{names[index]} | Score = {scores[index]:.4f}"
            )


if __name__ == "__main__":

    print("\n===== WEEK 12: EMBEDDINGS LAB =====")

    experiment_1_compare_search()
