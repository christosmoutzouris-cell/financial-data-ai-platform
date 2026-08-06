"""
FinSight AI — LangGraph Agent (API-embedded version)
======================================================
Ίδια λογική με το ai/agent/agent.py (standalone script), αλλά προσαρμοσμένο
να ζει μέσα στο FastAPI container. Ο agent χτίζεται ΜΙΑ ΦΟΡΑ όταν ξεκινάει
το API (βλ. main.py: _agent = build_agent()), όχι σε κάθε request — η
δημιουργία ChatOllama + graph έχει μικρό overhead που δεν θέλουμε να
πληρώνουμε ξανά και ξανά σε κάθε HTTP call.
"""

import psycopg2
import requests
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

# Ίδιο PG_CONN με το main.py — duplicated εδώ σκόπιμα (αντί για import από
# το main.py) ώστε να αποφύγουμε circular import (το main.py κάνει import
# από ΕΔΩ, όχι το αντίστροφο).
PG_CONN = {
    "host":     "finsight-postgres",
    "port":     5432,
    "user":     "finsight",
    "password": "finsight123",
    "dbname":   "finsight_db",
}

OLLAMA_HOST = "http://finsight-ollama:11434"
EMBED_MODEL = "nomic-embed-text"
GEN_MODEL   = "llama3.2"


def get_connection():
    return psycopg2.connect(**PG_CONN)


def get_embedding(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ══════════════════════════════════════════════════════════════════════════
# TOOLS (ίδια με το standalone agent.py)
# ══════════════════════════════════════════════════════════════════════════

@tool
def list_symbols() -> str:
    """Returns the list of stock symbols currently tracked by FinSight."""
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("SELECT DISTINCT symbol FROM gold_symbol_snapshot ORDER BY symbol;")
    symbols = [r[0] for r in cur.fetchall()]
    cur.close()
    conn.close()
    return ", ".join(symbols)


@tool
def get_snapshot(symbol: str) -> str:
    """
    Returns the current price, moving averages, sentiment, and AI predictions
    for a SINGLE stock symbol. Use this when the question is about ONE
    specific, named symbol (e.g. "What is AAPL's price?", "Is NVDA bullish?").
    Do NOT use this for general or multi-symbol questions.
    """
    symbol = symbol.upper()
    conn = get_connection()
    cur = conn.cursor()

    cur.execute(
        "SELECT price, ma5, ma20, ma5_signal, pct_change FROM gold_symbol_snapshot "
        "WHERE symbol = %s;", (symbol,)
    )
    snap = cur.fetchone()

    cur.execute(
        "SELECT sentiment, confidence FROM sentiment_scores "
        "WHERE symbol = %s ORDER BY analyzed_at DESC LIMIT 1;", (symbol,)
    )
    sent = cur.fetchone()

    cur.execute(
        "SELECT predicted_dir, confidence FROM price_direction_predictions "
        "WHERE symbol = %s ORDER BY predicted_at DESC LIMIT 1;", (symbol,)
    )
    pred = cur.fetchone()

    cur.close()
    conn.close()

    if not snap:
        return f"No data found for symbol {symbol}."

    parts = [f"{symbol}: price ${snap[0]}, MA5=${snap[1]}, MA20=${snap[2]}, "
             f"MA5 signal={snap[3]}, change={snap[4]}%."]
    if sent:
        parts.append(f"Sentiment: {sent[0]} (confidence {sent[1]}).")
    if pred:
        parts.append(f"AI direction prediction: {pred[0]} (confidence {pred[1]}).")
    return " ".join(parts)


@tool
def rag_search(question: str, symbol: str = "") -> str:
    """
    Searches FinSight's knowledge base (historical performance, sentiment,
    predictions) using semantic similarity search, and returns the most
    relevant facts as text. Use this for broader or analytical questions
    that a simple snapshot can't answer. Optionally pass a symbol to
    restrict the search to one stock; leave it empty to search across all
    symbols.
    """
    embedding = get_embedding(question)
    conn = get_connection()
    cur = conn.cursor()

    if symbol:
        cur.execute("""
            SELECT symbol, content FROM document_chunks
            WHERE symbol = %s
            ORDER BY embedding <=> %s::vector
            LIMIT 5;
        """, (symbol.upper(), embedding))
    else:
        cur.execute("""
            SELECT symbol, content FROM document_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT 5;
        """, (embedding,))

    rows = cur.fetchall()
    cur.close()
    conn.close()

    if not rows:
        return "No relevant information found in the knowledge base."
    return "\n".join(f"[{r[0]}] {r[1]}" for r in rows)


TOOLS = [list_symbols, get_snapshot, rag_search]


def build_agent():
    llm = ChatOllama(model=GEN_MODEL, base_url=OLLAMA_HOST, temperature=0.2)
    return create_react_agent(llm, TOOLS)


def ask(agent, question: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    return result["messages"][-1].content
