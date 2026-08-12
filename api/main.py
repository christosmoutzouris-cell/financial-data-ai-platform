"""
FinSight AI — FastAPI REST API

Εκθέτει τα δεδομένα του pipeline μέσω HTTP endpoints.

Αρχιτεκτονική:
- FastAPI: το web framework (σαν Flask αλλά πιο γρήγορο και με auto docs)
- Uvicorn: ο ASGI server που τρέχει το FastAPI
- Pydantic: validation των request/response schemas
- PostgreSQL: η βάση δεδομένων (ξεχωριστός container)

Endpoints:
GET  /                          → health check
GET  /symbols                   → λίστα active symbols
GET  /prices/{symbol}           → τελευταίες τιμές
GET  /sentiment/{symbol}        → sentiment scores
GET  /predictions/{symbol}      → LSTM + NN predictions
GET  /report/{symbol}           → LLM report
GET  /dashboard                 → συνοπτικά όλα μαζί
POST /symbols                   → προσθήκη νέου symbol
DELETE /symbols/{symbol}        → απενεργοποίηση symbol
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Optional
import psycopg2
import psycopg2.extras
from datetime import datetime
import requests
from agent_core import build_agent, ask as agent_ask

# Χτίζεται ΜΙΑ ΦΟΡΑ στην εκκίνηση του API, όχι σε κάθε request
_agent = build_agent()

# ── App initialization ─────────────────────────────────────────────────────
# FastAPI δημιουργεί αυτόματα:
# - /docs → Swagger UI (interactive documentation)
# - /redoc → ReDoc documentation
# - /openapi.json → OpenAPI schema
app = FastAPI(
    title="FinSight AI API",
    description="Financial Intelligence Platform — REST API",
    version="1.0.0",
)

# ── Database connection ────────────────────────────────────────────────────
PG_CONN = {
    "host":     "finsight-postgres",
    "port":     5432,
    "user":     "finsight",
    "password": "finsight123",
    "dbname":   "finsight_db",
}

# ── Ollama config (για RAG: embeddings + generation) ───────────────────────
OLLAMA_HOST  = "http://finsight-ollama:11434"
EMBED_MODEL  = "nomic-embed-text"
GEN_MODEL    = "llama3.2"

def get_db():
    """
    Επιστρέφει database connection.
    RealDictCursor: επιστρέφει rows ως dicts αντί για tuples
    π.χ. {"symbol": "AAPL", "price": 314.92} αντί για ("AAPL", 314.92)
    """
    conn   = psycopg2.connect(**PG_CONN)
    cursor = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    return conn, cursor


# ── Pydantic Models ────────────────────────────────────────────────────────
# Ορίζουν το schema των requests και responses
# FastAPI τα χρησιμοποιεί για validation και documentation

class SymbolCreate(BaseModel):
    """Schema για προσθήκη νέου symbol."""
    symbol:  str
    company: Optional[str] = None
    sector:  Optional[str] = None


class SymbolResponse(BaseModel):
    """Schema για response ενός symbol."""
    symbol:    str
    company:   Optional[str]
    sector:    Optional[str]
    is_active: bool

class RAGQuery(BaseModel):
    """Schema για ερώτηση στο RAG endpoint."""
    question: str
    top_k: Optional[int] = 5


class AgentQuery(BaseModel):
    """Schema για ερώτηση στον LangGraph agent."""
    question: str
    
# ══════════════════════════════════════════════════════════════════════════
# ENDPOINTS
# ══════════════════════════════════════════════════════════════════════════

@app.get("/")
def health_check():
    """
    Health check endpoint.
    Χρησιμοποιείται από monitoring tools για να ελέγξουν
    αν το API τρέχει σωστά.
    """
    return {
        "status":  "healthy",
        "service": "FinSight AI API",
        "version": "1.0.0",
        "timestamp": datetime.utcnow().isoformat(),
    }


@app.get("/symbols")
def get_symbols():
    """
    Επιστρέφει όλα τα active symbols από watched_symbols.
    
    Παράδειγμα response:
    [{"symbol": "AAPL", "company": "Apple Inc.", "sector": "Technology", "is_active": true}]
    """
    conn, cursor = get_db()
    try:
        cursor.execute("""
            SELECT symbol, company, sector, is_active
            FROM watched_symbols
            WHERE is_active = TRUE
            ORDER BY symbol
        """)
        return {"symbols": [dict(r) for r in cursor.fetchall()]}
    finally:
        cursor.close(); conn.close()


@app.post("/symbols", status_code=201)
def add_symbol(body: SymbolCreate):
    """
    Προσθέτει νέο symbol στη βάση.
    Μετά την επόμενη εκτέλεση του DAG, το pipeline θα το
    συμπεριλάβει αυτόματα.

    Body example:
    {"symbol": "TSLA", "company": "Tesla Inc.", "sector": "Automotive"}
    """
    conn, cursor = get_db()
    try:
        cursor.execute("""
            INSERT INTO watched_symbols (symbol, company, sector)
            VALUES (%s, %s, %s)
            ON CONFLICT (symbol) DO UPDATE SET is_active = TRUE
            RETURNING symbol, company, sector, is_active
        """, (body.symbol.upper(), body.company, body.sector))
        conn.commit()
        result = dict(cursor.fetchone())
        return {"message": f"Symbol {body.symbol} added", "symbol": result}
    except Exception as e:
        conn.rollback()
        raise HTTPException(status_code=400, detail=str(e))
    finally:
        cursor.close(); conn.close()


@app.delete("/symbols/{symbol}")
def deactivate_symbol(symbol: str):
    """
    Απενεργοποιεί ένα symbol (soft delete).
    Δεν διαγράφει τα ιστορικά δεδομένα.
    """
    conn, cursor = get_db()
    try:
        cursor.execute("""
            UPDATE watched_symbols SET is_active = FALSE
            WHERE symbol = %s
            RETURNING symbol
        """, (symbol.upper(),))
        conn.commit()
        if cursor.rowcount == 0:
            raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found")
        return {"message": f"Symbol {symbol} deactivated"}
    finally:
        cursor.close(); conn.close()


@app.get("/prices/{symbol}")
def get_prices(symbol: str, limit: int = 10):
    """
    Επιστρέφει τις τελευταίες τιμές για ένα symbol.
    
    Query params:
    - limit: πόσες τιμές να επιστρέψει (default: 10)
    
    Παράδειγμα: GET /prices/AAPL?limit=5
    """
    conn, cursor = get_db()
    try:
        # Gold snapshot — τελευταία τιμή με signals
        cursor.execute("""
            SELECT symbol, price, ma5, ma20, ma5_signal, pct_change, volume, event_time,
                   rsi14, macd, macd_hist, bb_upper, bb_lower, composite_score, recommendation
            FROM gold_symbol_snapshot
            WHERE symbol = %s
        """, (symbol.upper(),))
        snapshot = cursor.fetchone()

        # Streaming prices — τελευταία N ticks
        cursor.execute("""
            SELECT symbol, price, open, high, low, volume, event_time, ingested_at
            FROM stock_prices
            WHERE symbol = %s
            ORDER BY ingested_at DESC
            LIMIT %s
        """, (symbol.upper(), limit))
        ticks = [dict(r) for r in cursor.fetchall()]

        if not snapshot and not ticks:
            raise HTTPException(status_code=404, detail=f"Symbol {symbol} not found")

        return {
            "symbol":   symbol.upper(),
            "snapshot": dict(snapshot) if snapshot else None,
            "ticks":    ticks,
        }
    finally:
        cursor.close(); conn.close()


@app.get("/sentiment/{symbol}")
def get_sentiment(symbol: str):
    """
    Επιστρέφει sentiment analysis για ένα symbol.
    Περιλαμβάνει rule-based και NN sentiment.
    """
    conn, cursor = get_db()
    try:
        # Rule-based sentiment
        cursor.execute("""
            SELECT headline, sentiment, confidence, analyzed_at
            FROM sentiment_scores
            WHERE symbol = %s
            ORDER BY analyzed_at DESC LIMIT 5
        """, (symbol.upper(),))
        rule_based = [dict(r) for r in cursor.fetchall()]

        # NN sentiment
        cursor.execute("""
            SELECT headline, nn_sentiment, nn_confidence, analyzed_at
            FROM sentiment_nn_scores
            WHERE symbol = %s
            ORDER BY analyzed_at DESC LIMIT 5
        """, (symbol.upper(),))
        nn_scores = [dict(r) for r in cursor.fetchall()]

        return {
            "symbol":     symbol.upper(),
            "rule_based": rule_based,
            "nn_scores":  nn_scores,
        }
    finally:
        cursor.close(); conn.close()


@app.get("/llm-sentiment/{symbol}")
def get_llm_sentiment(symbol: str, limit: int = 10):
    """
    Επιστρέφει τις πιο πρόσφατες LLM-based sentiment αναλύσεις για ένα
    symbol, με few-shot RAG guidance και buy/sell/hold recommendation.
    Διαφορετικό κανάλι από το /sentiment/{symbol} (rule-based + NN).
    """
    conn, cursor = get_db()
    try:
        cursor.execute("""
            SELECT symbol, headline, sentiment, confidence,
                   recommendation, reasoning,matched_examples, model, analyzed_at
            FROM llm_sentiment_analysis
            WHERE symbol = %s
            ORDER BY analyzed_at DESC
            LIMIT %s
        """, (symbol.upper(), limit))
        results = [dict(r) for r in cursor.fetchall()]

        if not results:
            raise HTTPException(
                status_code=404,
                detail=f"No LLM sentiment analysis found for {symbol}"
            )

        return {"symbol": symbol.upper(), "analyses": results}
    finally:
        cursor.close(); conn.close()
        

@app.get("/predictions/{symbol}")
def get_predictions(symbol: str):
    """
    Επιστρέφει AI predictions για ένα symbol:
    - LSTM price prediction
    - NN price direction
    - Accuracy report (αν υπάρχει)
    """
    conn, cursor = get_db()
    try:
        # LSTM predictions
        cursor.execute("""
            SELECT current_price, predicted_price, predicted_change,
                   predicted_direction, actual_price, direction_correct,
                   predicted_at, evaluated_at
            FROM price_predictions
            WHERE symbol = %s
            ORDER BY predicted_at DESC LIMIT 5
        """, (symbol.upper(),))
        lstm = [dict(r) for r in cursor.fetchall()]

        # NN direction
        cursor.execute("""
            SELECT predicted_dir, confidence, prob_up, prob_down, predicted_at
            FROM price_direction_predictions
            WHERE symbol = %s
            ORDER BY predicted_at DESC LIMIT 1
        """, (symbol.upper(),))
        nn_dir = cursor.fetchone()

        # Accuracy summary
        cursor.execute("""
            SELECT
                COUNT(*) as total,
                SUM(CASE WHEN direction_correct THEN 1 END) as correct,
                ROUND(AVG(price_error)::numeric, 2) as avg_error
            FROM price_predictions
            WHERE symbol = %s AND evaluated_at IS NOT NULL
        """, (symbol.upper(),))
        accuracy = cursor.fetchone()

        return {
            "symbol":           symbol.upper(),
            "lstm_predictions": lstm,
            "nn_direction":     dict(nn_dir) if nn_dir else None,
            "accuracy_summary": dict(accuracy) if accuracy else None,
        }
    finally:
        cursor.close(); conn.close()


@app.get("/report/{symbol}")
def get_report(symbol: str):
    """
    Επιστρέφει το τελευταίο LLM-generated report για ένα symbol.
    """
    conn, cursor = get_db()
    try:
        cursor.execute("""
            SELECT symbol, report, model, generated_at
            FROM llm_reports
            WHERE symbol = %s
            ORDER BY generated_at DESC LIMIT 1
        """, (symbol.upper(),))
        report = cursor.fetchone()

        if not report:
            raise HTTPException(
                status_code=404,
                detail=f"No report found for {symbol}"
            )

        return dict(report)
    finally:
        cursor.close(); conn.close()


@app.post("/rag/query")
def rag_query(body: RAGQuery):
    """
    RAG endpoint: παίρνει μια ερώτηση σε φυσική γλώσσα, ανακτά τα πιο σχετικά
    κομμάτια δεδομένων από το document_chunks (pgvector similarity search),
    και τα δίνει στο Llama 3.2 για να φτιάξει μια απάντηση βασισμένη σε αυτά.

    Body example:
    {"question": "How is AAPL performing?", "top_k": 5}
    """
    # ── Βήμα 1: embed την ερώτηση ──
    try:
        embed_resp = requests.post(
            f"{OLLAMA_HOST}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": body.question},
            timeout=30,
        )
        embed_resp.raise_for_status()
        query_embedding = embed_resp.json()["embedding"]
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Embedding service error: {e}")

    # ── Βήμα 2: similarity search στο pgvector ──
    conn, cursor = get_db()
    try:
        cursor.execute("""
            SELECT symbol, source_table, content,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (query_embedding, query_embedding, body.top_k))
        chunks = [dict(r) for r in cursor.fetchall()]
    finally:
        cursor.close(); conn.close()

    if not chunks:
        raise HTTPException(status_code=404, detail="No document chunks found — has ingestion run yet?")

    # ── Βήμα 3: φτιάξε το prompt με το context ──
    context = "\n".join(f"- {c['content']}" for c in chunks)
    prompt = (
        "You are a concise financial analyst. Answer the question using ONLY "
        "the context below. If the context doesn't contain enough information, "
        "say so explicitly. Keep the answer to 3-4 sentences.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {body.question}\n\n"
        "Answer:"
    )

    # ── Βήμα 4: κάλεσε το Llama 3.2 για generation ──
    try:
        gen_resp = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": GEN_MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0.3}},
            timeout=180,
        )
        gen_resp.raise_for_status()
        answer = gen_resp.json()["response"].strip()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"LLM generation error: {e}")

    return {
        "question": body.question,
        "answer":   answer,
        "sources":  chunks,
    }

@app.post("/rag/query/{symbol}")
def rag_query_symbol(symbol: str, body: RAGQuery):
    """
    Ίδιο με το /rag/query, αλλά περιορισμένο σε ΕΝΑ symbol —
    αποφεύγει cross-symbol contamination όταν ξέρεις ήδη ποιο symbol ρωτάς.
    """
    symbol = symbol.upper()

    try:
        embed_resp = requests.post(
            f"{OLLAMA_HOST}/api/embeddings",
            json={"model": EMBED_MODEL, "prompt": body.question},
            timeout=30,
        )
        embed_resp.raise_for_status()
        query_embedding = embed_resp.json()["embedding"]
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"Embedding service error: {e}")

    conn, cursor = get_db()
    try:
        cursor.execute("""
            SELECT symbol, source_table, content,
                   1 - (embedding <=> %s::vector) AS similarity
            FROM document_chunks
            WHERE symbol = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (query_embedding, symbol, query_embedding, body.top_k))
        chunks = [dict(r) for r in cursor.fetchall()]
    finally:
        cursor.close(); conn.close()

    if not chunks:
        raise HTTPException(status_code=404, detail=f"No document chunks found for {symbol}")

    context = "\n".join(f"- {c['content']}" for c in chunks)
    prompt = (
        "You are a concise financial analyst. Answer the question using ONLY "
        "the context below. If the context doesn't contain enough information, "
        "say so explicitly. Keep the answer to 3-4 sentences.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {body.question}\n\n"
        "Answer:"
    )

    try:
        gen_resp = requests.post(
            f"{OLLAMA_HOST}/api/generate",
            json={"model": GEN_MODEL, "prompt": prompt, "stream": False, "options": {"temperature": 0.3}},
            timeout=180,
        )
        gen_resp.raise_for_status()
        answer = gen_resp.json()["response"].strip()
    except requests.RequestException as e:
        raise HTTPException(status_code=502, detail=f"LLM generation error: {e}")

    return {
        "symbol":   symbol,
        "question": body.question,
        "answer":   answer,
        "sources":  chunks,
    }
    

@app.post("/agent/query")
def agent_query(body: AgentQuery):
    """
    Στέλνει την ερώτηση σε έναν LangGraph agent που έχει πρόσβαση σε 3 tools
    (list_symbols, get_snapshot, rag_search) και αποφασίζει μόνος του ποιο/ποια
    να καλέσει πριν απαντήσει.
    """
    try:
        answer = agent_ask(_agent, body.question)
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Agent error: {e}")
    return {"question": body.question, "answer": answer}


@app.get("/dashboard")
def get_dashboard():
    """
    Συνοπτικό dashboard με όλα τα symbols.
    Ένα endpoint που επιστρέφει όλα τα βασικά δεδομένα.
    Χρήσιμο για frontend που θέλει να φορτώσει όλα μαζί.
    """
    conn, cursor = get_db()
    try:
        # Gold snapshots για όλα τα symbols
        cursor.execute("""
           SELECT
               g.symbol,
               g.price,
               g.ma5,
               g.ma20,
               g.ma5_signal,
               g.pct_change,
               g.rsi14,
               g.macd_hist,
               g.composite_score,
               g.recommendation,
               s.sentiment,
               s.confidence as sentiment_confidence,
               p.predicted_direction as lstm_direction,
               p.predicted_change as lstm_change,
               d.predicted_dir as nn_direction,
               l.report as llm_report
           FROM gold_symbol_snapshot g
           LEFT JOIN LATERAL (
               SELECT sentiment, confidence
               FROM sentiment_scores
               WHERE symbol = g.symbol
               ORDER BY analyzed_at DESC LIMIT 1
           ) s ON TRUE
           LEFT JOIN LATERAL (
               SELECT predicted_direction, predicted_change
               FROM price_predictions
               WHERE symbol = g.symbol
               ORDER BY predicted_at DESC LIMIT 1
           ) p ON TRUE
           LEFT JOIN LATERAL (
               SELECT predicted_dir
               FROM price_direction_predictions
               WHERE symbol = g.symbol
               ORDER BY predicted_at DESC LIMIT 1
           ) d ON TRUE
           LEFT JOIN LATERAL (
               SELECT report
               FROM llm_reports
               WHERE symbol = g.symbol
               ORDER BY generated_at DESC LIMIT 1
           ) l ON TRUE
           ORDER BY g.symbol
       """)
        rows = [dict(r) for r in cursor.fetchall()]

        return {
            "timestamp": datetime.utcnow().isoformat(),
            "count":     len(rows),
            "symbols":   rows,
        }
    finally:
        cursor.close(); conn.close()
        

'''
Τώρα δοκίμασε στο Postman όλα τα endpoints:
GET http://localhost:8088/symbols
GET http://localhost:8088/dashboard
GET http://localhost:8088/prices/AAPL
GET http://localhost:8088/sentiment/AAPL
GET http://localhost:8088/predictions/AAPL
GET http://localhost:8088/report/AAPL
Και δοκίμασε και ένα POST για να προσθέσεις νέο symbol:
POST http://localhost:8088/symbols
'''
