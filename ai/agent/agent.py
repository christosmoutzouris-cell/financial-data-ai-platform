"""
FinSight AI — LangGraph Agent
==============================
Standalone script (τρέξε το manually πρώτα, πριν το κάνουμε FastAPI endpoint).

Τι κάνει διαφορετικό από το /rag/query:
Το /rag/query είναι ΠΑΝΤΑ η ίδια αλυσίδα: embed → retrieve → generate.
Αυτός ο agent έχει 3 "εργαλεία" στη διάθεσή του και το ΙΔΙΟ το LLM αποφασίζει
ποιο/ποια να καλέσει, ανάλογα με την ερώτηση — μπορεί και να καλέσει
παραπάνω από ένα, το ένα μετά το άλλο, πριν απαντήσει τελικά.

Ροή (LangGraph ReAct pattern):
    [ερώτηση] → [LLM: ποιο tool χρειάζομαι;]
                     ↓ (αν διάλεξε tool)
                [εκτέλεση tool] → πίσω στο LLM με το αποτέλεσμα
                     ↓ (αν το LLM αποφασίσει ότι έχει αρκετά στοιχεία)
                [τελική απάντηση σε φυσική γλώσσα]

Σημείωση για local models: το llama3.2 (3B) υποστηρίζει tool-calling μέσω
Ollama, αλλά είναι μικρότερο μοντέλο από π.χ. GPT-4 — μπορεί περιστασιακά να
διαλέξει "λάθος" tool ή να μην καλέσει tool καν όταν θα έπρεπε. Αυτό είναι
φυσιολογικό μέρος της εκμάθησης agents σε local/μικρά μοντέλα.
"""

import os
import requests
import psycopg2
from langchain_core.tools import tool
from langchain_ollama import ChatOllama
from langgraph.prebuilt import create_react_agent

# --- Config (ίδιο pattern με τα υπόλοιπα finsight-ai-* components) ---
DB_HOST = os.getenv("DB_HOST", "finsight-postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "finsight_db")
DB_USER = os.getenv("POSTGRES_USER", "finsight")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://finsight-ollama:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
GEN_MODEL   = os.getenv("GEN_MODEL", "llama3.2")


def get_connection():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASSWORD,
    )


def get_embedding(text: str) -> list[float]:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


# ══════════════════════════════════════════════════════════════════════════
# TOOLS
# Κάθε @tool function γίνεται ορατή στο LLM μαζί με το docstring της —
# το docstring ΕΙΝΑΙ η περιγραφή που διαβάζει το LLM για να αποφασίσει πότε
# να το χρησιμοποιήσει. Γι' αυτό είναι κρίσιμο να είναι σαφές, στα Αγγλικά
# (το llama3.2 έχει εκπαιδευτεί κυρίως σε αγγλικά tool-descriptions).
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
    that a simple snapshot can't answer (e.g. "How has AAPL performed this
    month?", "What's the overall market sentiment?"). Optionally pass a
    symbol to restrict the search to one stock; leave it empty to search
    across all symbols.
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


# ══════════════════════════════════════════════════════════════════════════
# AGENT
# create_react_agent είναι ένα ready-made LangGraph: φτιάχνει αυτόματα το
# state graph (LLM node ↔ tool execution node, με βρόχο μεταξύ τους) ώστε
# να μη χρειάζεται να το χτίσουμε node-by-node εμείς οι ίδιοι — καλό σημείο
# εκκίνησης πριν φτιάξουμε ποτέ custom graph με δικά μας nodes.
# ══════════════════════════════════════════════════════════════════════════

def build_agent():
    llm = ChatOllama(model=GEN_MODEL, base_url=OLLAMA_HOST, temperature=0.2)
    return create_react_agent(llm, TOOLS)


def ask(agent, question: str) -> str:
    result = agent.invoke({"messages": [{"role": "user", "content": question}]})
    # Το "messages" περιέχει ολόκληρο το ιστορικό (ερώτηση, tool calls, tool
    # results, τελική απάντηση). Η τελική απάντηση είναι πάντα το ΤΕΛΕΥΤΑΙΟ
    # μήνυμα στη λίστα.
    return result["messages"][-1].content


if __name__ == "__main__":
    import sys
    question = sys.argv[1] if len(sys.argv) > 1 else "How is AAPL performing?"

    print(f"[agent] Question: {question}\n")
    agent = build_agent()
    answer = ask(agent, question)
    print(f"[agent] Answer:\n{answer}")
