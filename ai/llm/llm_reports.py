"""
LLM Financial Reports με Ollama

Τι κάνει:
1. Διαβάζει από PostgreSQL: τιμές, sentiment, LSTM predictions,
   NN predictions, gold metrics
2. Φτιάχνει structured prompt για κάθε symbol
3. Στέλνει στο Ollama (Llama 3.2) που τρέχει τοπικά
4. Αποθηκεύει το natural language report στη βάση
5. (ΝΕΟ) Κάνει επιπλέον RAG retrieval πάνω σε μια σταθερή ερώτηση
   ("How is {symbol} performing overall?") πάνω στα document_chunks
   (γεμισμένα από το rag_ingestion.py) και αποθηκεύει την απάντηση
   στη νέα στήλη rag_answer.

Γιατί Ollama και όχι OpenAI/Claude;
- Τοπικό = δωρεάν, χωρίς API key, χωρίς internet
- Private = τα financial δεδομένα δεν φεύγουν από τον υπολογιστή
- Production pattern: πολλές εταιρείες χρησιμοποιούν local LLM
  για sensitive financial data
"""

import logging
import json
import math
import requests
import psycopg2
from datetime import datetime, timezone
import sys
sys.path.append("/app")
from common.db_utils import get_active_symbols, get_connection

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [LLM] %(levelname)s — %(message)s"
)
log = logging.getLogger(__name__)

# Ollama τρέχει στο ίδιο Docker network
OLLAMA_URL = "http://finsight-ollama:11434/api/generate"
MODEL      = "llama3.2"

# (ΝΕΟ) Για το RAG answer — embeddings API + ίδιο generation model
OLLAMA_EMBED_URL = "http://finsight-ollama:11434/api/embeddings"
EMBED_MODEL      = "nomic-embed-text"


# ══════════════════════════════════════════════════════════════════════════
# DATA COLLECTION
# ══════════════════════════════════════════════════════════════════════════

def get_symbol_data(symbol: str) -> dict:
    conn   = get_connection()
    cursor = conn.cursor()
    data   = {"symbol": symbol}

    try:
        cursor.execute("""
            SELECT price, ma5, ma20, ma5_signal, pct_change, volume,
                   rsi14, macd_hist, composite_score, recommendation
            FROM gold_symbol_snapshot WHERE symbol = %s
        """, (symbol,))
        row = cursor.fetchone()
        if row:
            data["price"]      = float(row[0])
            data["ma5"]        = float(row[1]) if row[1] else None
            data["ma20"]       = float(row[2]) if row[2] else None
            data["ma5_signal"] = row[3]
            data["pct_change"] = float(row[4]) if row[4] else 0
            data["volume"]     = int(row[5]) if row[5] else 0
            data["rsi14"]           = float(row[6]) if row[6] is not None else None
            data["macd_hist"]       = float(row[7]) if row[7] is not None else None
            data["composite_score"] = int(row[8]) if row[8] is not None else None
            data["recommendation"]  = row[9]
    except Exception as e:
        log.warning(f"{symbol}: gold_symbol_snapshot not available — {e}")

    try:
        cursor.execute("""
            SELECT date, open, high, low, close, daily_return
            FROM daily_stock_summary
            WHERE symbol = %s ORDER BY date DESC LIMIT 1
        """, (symbol,))
        row = cursor.fetchone()
        if row:
            data["last_date"]    = str(row[0])
            data["daily_return"] = float(row[5]) if row[5] else 0
            data["daily_close"]  = float(row[4]) if row[4] else None
    except Exception as e:
        log.warning(f"{symbol}: daily_stock_summary not available — {e}")

    try:
        cursor.execute("""
            SELECT headline, sentiment, confidence
            FROM sentiment_scores
            WHERE symbol = %s ORDER BY analyzed_at DESC LIMIT 3
        """, (symbol,))
        data["sentiment_headlines"] = [
            {"text": r[0], "sentiment": r[1], "confidence": float(r[2])}
            for r in cursor.fetchall()
        ]
    except Exception as e:
        log.warning(f"{symbol}: sentiment_scores not available — {e}")
        data["sentiment_headlines"] = []

    try:
        cursor.execute("""
            SELECT AVG(score_positive), AVG(score_negative),
                   AVG(nn_confidence), MODE() WITHIN GROUP (ORDER BY nn_sentiment)
            FROM sentiment_nn_scores
            WHERE symbol = %s AND analyzed_at > NOW() - INTERVAL '1 day'
        """, (symbol,))
        row = cursor.fetchone()
        if row and row[0]:
            data["nn_sentiment"] = {
                "avg_positive":   round(float(row[0]), 3),
                "avg_negative":   round(float(row[1]), 3),
                "avg_confidence": round(float(row[2]), 3),
                "dominant":       row[3],
            }
    except Exception as e:
        log.warning(f"{symbol}: sentiment_nn_scores not available — {e}")

    try:
        cursor.execute("""
            SELECT current_price, predicted_price, predicted_change, predicted_direction
            FROM price_predictions
            WHERE symbol = %s ORDER BY predicted_at DESC LIMIT 1
        """, (symbol,))
        row = cursor.fetchone()
        if row:
            data["lstm_prediction"] = {
                "current_price":    float(row[0]),
                "predicted_price":  float(row[1]),
                "predicted_change": float(row[2]),
                "direction":        row[3],
            }
    except Exception as e:
        log.warning(f"{symbol}: price_predictions not available — {e}")

    try:
        cursor.execute("""
            SELECT predicted_dir, confidence, prob_up, prob_down
            FROM price_direction_predictions
            WHERE symbol = %s ORDER BY predicted_at DESC LIMIT 1
        """, (symbol,))
        row = cursor.fetchone()
        if row:
            data["nn_direction"] = {
                "direction":  row[0],
                "confidence": float(row[1]),
                "prob_up":    float(row[2]),
                "prob_down":  float(row[3]),
            }
    except Exception as e:
        log.warning(f"{symbol}: price_direction_predictions not available — {e}")

    cursor.close()
    conn.close()
    return data


# ══════════════════════════════════════════════════════════════════════════
# PROMPT BUILDING
# ══════════════════════════════════════════════════════════════════════════

def build_prompt(data: dict) -> str:
    symbol = data["symbol"]

    sentiment_text = ""
    if data.get("sentiment_headlines"):
        for h in data["sentiment_headlines"]:
            sentiment_text += f"  - '{h['text']}' → {h['sentiment']} ({h['confidence']:.2f})\n"

    nn_sent_text = ""
    if data.get("nn_sentiment"):
        nn = data["nn_sentiment"]
        nn_sent_text = (f"Neural Network Sentiment: {nn['dominant']} "
                       f"(pos={nn['avg_positive']:.2f}, neg={nn['avg_negative']:.2f})")

    lstm_text = ""
    if data.get("lstm_prediction"):
        p = data["lstm_prediction"]
        lstm_text = (f"LSTM Prediction: ${p['predicted_price']:.2f} "
                    f"({p['predicted_change']:+.2f}%) → {p['direction']}")

    nn_dir_text = ""
    if data.get("nn_direction"):
        d = data["nn_direction"]
        nn_dir_text = (f"NN Direction: {d['direction']} "
                      f"(confidence={d['confidence']:.2f}, "
                      f"P(UP)={d['prob_up']:.2f})")

    prompt = f"""You are a concise financial analyst. Write a brief 3-sentence analysis for {symbol} stock.

CURRENT DATA:
- Price: ${data.get('price', 'N/A'):.2f}
- MA5: ${data.get('ma5', 0):.2f} | MA20: ${data.get('ma20', 0):.2f}
- MA5 Signal: {data.get('ma5_signal', 'N/A')}
- Daily Return: {data.get('daily_return', 0):+.2f}%
- Volume: {data.get('volume', 0):,}
- RSI(14): {data.get('rsi14', 'N/A')} | MACD histogram: {data.get('macd_hist', 'N/A')}
- Composite technical score: {data.get('composite_score', 'N/A')} → {data.get('recommendation', 'N/A')}



NEWS SENTIMENT:
{sentiment_text}
{nn_sent_text}

AI PREDICTIONS:
{lstm_text}
{nn_dir_text}

Write exactly 3 sentences:
1. Current price action and trend
2. Sentiment analysis summary  
3. Short-term outlook based on predictions

Be concise, factual, and professional. Max 100 words total."""

    return prompt


# ══════════════════════════════════════════════════════════════════════════
# LLM CALL
# ══════════════════════════════════════════════════════════════════════════

def call_ollama(prompt: str) -> str:
    try:
        response = requests.post(
            OLLAMA_URL,
            json={
                "model":  MODEL,
                "prompt": prompt,
                "stream": False,
                "options": {
                    "temperature": 0.3,
                    "top_p":       0.9,
                    "max_tokens":  200,
                }
            },
            timeout=120
        )
        response.raise_for_status()
        return response.json()["response"].strip()
    except Exception as e:
        log.error(f"Ollama error: {e}")
        return f"Unable to generate report: {e}"


# ══════════════════════════════════════════════════════════════════════════
# RAG ANSWER (ΝΕΟ)
# Κάνει retrieval πάνω στα raw δεδομένα (document_chunks, γεμισμένα από το
# rag_ingestion.py) και ρωτάει το LLM μια σταθερή ερώτηση — ανεξάρτητο κανάλι
# από το build_prompt/get_symbol_data παραπάνω.
# ══════════════════════════════════════════════════════════════════════════

def get_embedding(text: str) -> list[float]:
    resp = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def get_rag_answer(symbol: str, top_k: int = 5):
    """
    Ρωτάει μια σταθερή ερώτηση πάνω στα document_chunks (pgvector similarity
    search) και επιστρέφει την απάντηση του LLM. Επιστρέφει None αν δεν
    υπάρχουν ακόμα chunks γι' αυτό το symbol.
    """
    question = f"How is {symbol} performing overall?"

    try:
        embedding = get_embedding(question)
    except Exception as e:
        log.warning(f"{symbol}: RAG embedding failed — {e}")
        return None

    conn   = get_connection()
    cursor = conn.cursor()
    try:
        cursor.execute("""
            SELECT content
            FROM document_chunks
            WHERE symbol = %s
            ORDER BY embedding <=> %s::vector
            LIMIT %s
        """, (symbol, embedding, top_k))
        rows = cursor.fetchall()
    finally:
        cursor.close()
        conn.close()

    if not rows:
        log.warning(f"{symbol}: no document_chunks found — skipping RAG answer")
        return None

    context = "\n".join(f"- {r[0]}" for r in rows)
    prompt = (
        "You are a concise financial analyst. Answer the question using ONLY "
        "the context below. Keep the answer to 3-4 sentences.\n\n"
        f"Context:\n{context}\n\n"
        f"Question: {question}\n\nAnswer:"
    )
    return call_ollama(prompt)


# ══════════════════════════════════════════════════════════════════════════
# JSON SANITIZATION (ΝΕΟ — bugfix)
# Το data_snapshot μπορεί να περιέχει NaN (π.χ. daily_return όταν δεν υπάρχει
# αρκετό ιστορικό). Η Python επιτρέπει float('nan'), αλλά το JSON spec ΔΕΝ το
# επιτρέπει επίσημα — το json.dumps() το γράφει ως literal "NaN" token, που
# το Postgres jsonb ΑΠΟΡΡΙΠΤΕΙ ως άκυρο JSON. Λύση: recursively αντικαθιστούμε
# NaN/Infinity με None πριν το json.dumps.
# ══════════════════════════════════════════════════════════════════════════

def _sanitize_for_json(obj):
    if isinstance(obj, float):
        if math.isnan(obj) or math.isinf(obj):
            return None
        return obj
    if isinstance(obj, dict):
        return {k: _sanitize_for_json(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_sanitize_for_json(v) for v in obj]
    return obj


# ══════════════════════════════════════════════════════════════════════════
# STORAGE
# ══════════════════════════════════════════════════════════════════════════

def save_reports(reports: list[dict]):
    conn   = get_connection()
    cursor = conn.cursor()

    cursor.execute("""
        CREATE TABLE IF NOT EXISTS llm_reports (
            id           BIGSERIAL PRIMARY KEY,
            symbol       VARCHAR(10)   NOT NULL,
            report       TEXT          NOT NULL,
            model        VARCHAR(50)   DEFAULT 'llama3.2',
            data_snapshot JSONB,
            generated_at TIMESTAMPTZ   DEFAULT NOW()
        );
    """)
    cursor.execute("""
        ALTER TABLE llm_reports ADD COLUMN IF NOT EXISTS rag_answer TEXT;
    """)

    for r in reports:
        clean_data = _sanitize_for_json(r["data"])
        cursor.execute("""
            INSERT INTO llm_reports (symbol, report, model, data_snapshot, rag_answer)
            VALUES (%s, %s, %s, %s, %s)
        """, (
            r["symbol"],
            r["report"],
            MODEL,
            json.dumps(clean_data),
            r.get("rag_answer"),
        ))

    conn.commit()
    cursor.close()
    conn.close()
    log.info(f"✓ Έγραψα {len(reports)} LLM reports")


# ══════════════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════════════

def main():
    log.info("=" * 60)
    log.info("  FinSight LLM Financial Reports")
    log.info("=" * 60)

    symbols = get_active_symbols()
    reports = []

    for symbol in symbols:
        log.info(f"\n{'─'*40}")
        log.info(f"Generating report for {symbol}...")

        data   = get_symbol_data(symbol)
        prompt = build_prompt(data)

        log.info(f"Calling Ollama ({MODEL})...")
        report = call_ollama(prompt)

        rag_answer = get_rag_answer(symbol)
        if rag_answer:
            log.info(f"\n🔎 {symbol} RAG ANSWER:")
            log.info(f"{rag_answer}")

        log.info(f"\n📊 {symbol} REPORT:")
        log.info(f"{report}")

        reports.append({
            "symbol":     symbol,
            "report":     report,
            "data":       data,
            "rag_answer": rag_answer,
        })

    save_reports(reports)

    log.info("\n" + "=" * 60)
    log.info("  LLM Reports Complete")
    log.info("=" * 60)


if __name__ == "__main__":
    main()