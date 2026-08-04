"""
FinSight AI — RAG Retrieval Test
=================================
Standalone script για να δοκιμάσουμε το similarity search ΠΡΙΝ το συνδέσουμε
με το LLM ή το κάνουμε FastAPI endpoint. Τρέξε το χειροκίνητα με μια ερώτηση
και δες τι chunks επιστρέφει.

Χρήση:
    docker run --rm --network finsight-ai_default --env-file .env \
        -v ${PWD}/ai/rag:/app finsight-ai-rag python retrieval_test.py "Πώς πάει η AAPL;"
"""

import os
import sys
import psycopg2
import requests

DB_HOST = os.getenv("DB_HOST", "finsight-postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "finsight_db")
DB_USER = os.getenv("POSTGRES_USER", "finsight")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://finsight-ollama:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def get_embedding(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def retrieve(question: str, top_k: int = 5):
    query_embedding = get_embedding(question)

    conn = psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASSWORD,
    )
    cur = conn.cursor()

    # Το %s::vector μετατρέπει τη λίστα Python σε pgvector type.
    # embedding <=> %s είναι cosine distance — ΜΙΚΡΟΤΕΡΗ τιμή = πιο όμοιο.
    cur.execute(
        """
        SELECT symbol, source_table, content,
               1 - (embedding <=> %s::vector) AS similarity
        FROM document_chunks
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
        """,
        (query_embedding, query_embedding, top_k),
    )
    results = cur.fetchall()
    cur.close()
    conn.close()
    return results


if __name__ == "__main__":
    question = sys.argv[1] if len(sys.argv) > 1 else "Πώς πάει η AAPL;"
    print(f"[retrieval_test] Question: {question}\n")

    results = retrieve(question)
    for i, (symbol, source, content, similarity) in enumerate(results, 1):
        print(f"{i}. [{symbol} / {source}] similarity={similarity:.4f}")
        print(f"   {content}\n")