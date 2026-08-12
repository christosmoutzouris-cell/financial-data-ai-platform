"""
FinSight AI — RAG Ingestion
============================
Τρέχει σαν Airflow task (μετά το lstm_evaluate_predictions), μία φορά ανά batch pipeline run.

Τι κάνει:
1. Διαβάζει τα πιο πρόσφατα RAW δεδομένα ανά symbol από: gold_symbol_snapshot,
   sentiment_scores, sentiment_nn_scores, price_predictions, price_direction_predictions,
   fct_stock_performance, dim_symbol_stats
   → ΣΚΟΠΙΜΑ ΔΕΝ περιλαμβάνουμε το llm_reports εδώ: θα ήταν κυκλικό RAG
     (το LLM θα διάβαζε το δικό του προηγούμενο output σαν "πηγή αλήθειας").
     Το llm_reports.py τώρα κάνει το αντίστροφο: καλεί το /rag/query/{symbol}
     (πάνω σε αυτά τα raw δεδομένα) για να φτιάξει τη στήλη rag_answer.
2. Μετατρέπει κάθε πηγή σε ένα σύντομο, φυσικό κείμενο ("document") ανά symbol
   → ΔΕΝ κάνουμε char-based chunking εδώ γιατί τα κείμενα είναι ήδη μικρά (1-3 προτάσεις).
     Chunking θα χρειαζόταν αν το source ήταν π.χ. ένα ολόκληρο PDF report.
3. Καλεί το Ollama embeddings API (nomic-embed-text, 768 dims) για κάθε document
4. Σβήνει τα παλιά chunks του ίδιου (symbol, source_table) και γράφει τα νέα
   → "replace" αντί για "append" ώστε το document_chunks να μην γεμίζει με stale ιστορικό
     δεδομένα που έχουν ήδη αντικατασταθεί από νεότερα numbers.
"""

import os
import json
import psycopg2
import requests
from datetime import datetime

# --- Config μέσω env vars (ίδιο pattern με τα υπόλοιπα finsight-ai-* components) ---
DB_HOST = os.getenv("DB_HOST", "finsight-postgres")   # δεν υπάρχει στο .env, δικό μας default
DB_PORT = os.getenv("DB_PORT", "5432")                 # δεν υπάρχει στο .env, δικό μας default
DB_NAME = os.getenv("POSTGRES_DB", "finsight_db")      # ίδιο όνομα με το .env
DB_USER = os.getenv("POSTGRES_USER", "finsight")       # ίδιο όνομα με το .env
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")           # ίδιο όνομα με το .env

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://finsight-ollama:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


def get_connection():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASSWORD,
    )


def get_embedding(text: str) -> list[float]:
    """Καλεί το Ollama embeddings API. Επιστρέφει λίστα 768 floats."""
    resp = requests.post(
        f"{OLLAMA_HOST}/api/embeddings",
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=30,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def get_symbols(cur) -> list[str]:
    """Παίρνει τη λίστα symbols από το gold_symbol_snapshot (πάντα populated μετά το silver_to_gold)."""
    cur.execute("SELECT DISTINCT symbol FROM gold_symbol_snapshot;")
    return [row[0] for row in cur.fetchall()]


# --- Ένα builder function ανά data source. Κάθε builder επιστρέφει (text, metadata) ή None. ---

def build_snapshot_doc(cur, symbol):
    cur.execute(
        "SELECT price, ma5, ma20, ma5_signal, pct_change, "
        "rsi14, macd_hist, bb_upper, bb_lower, composite_score, recommendation "
        "FROM gold_symbol_snapshot WHERE symbol = %s;", (symbol,)
    )
    row = cur.fetchone()
    if not row:
        return None
    price, ma5, ma20, ma5_signal, pct_change, rsi14, macd_hist, bb_upper, bb_lower, composite_score, recommendation = row
    text = (
        f"{symbol} latest snapshot: price ${price}, 5-day moving average ${ma5}, "
        f"20-day moving average ${ma20}, MA5 signal is {ma5_signal}, "
        f"percentage change {pct_change}%. Technical indicators: RSI(14)={rsi14}, "
        f"MACD histogram={macd_hist}, Bollinger Bands upper=${bb_upper} lower=${bb_lower}. "
        f"Composite multi-indicator score is {composite_score}, overall recommendation: {recommendation}."
    )
    return text, {"price": float(price) if price else None, "recommendation": recommendation}


def build_sentiment_doc(cur, symbol):
    cur.execute(
        "SELECT sentiment, confidence FROM sentiment_scores "
        "WHERE symbol = %s ORDER BY analyzed_at DESC LIMIT 1;", (symbol,)
    )
    rule_based = cur.fetchone()

    cur.execute(
        "SELECT nn_sentiment, nn_confidence FROM sentiment_nn_scores "
        "WHERE symbol = %s ORDER BY analyzed_at DESC LIMIT 1;", (symbol,)
    )
    nn_based = cur.fetchone()

    if not rule_based and not nn_based:
        return None

    parts = [f"Sentiment analysis for {symbol}:"]
    if rule_based:
        parts.append(f"rule-based sentiment is {rule_based[0]} (confidence {rule_based[1]}).")
    if nn_based:
        parts.append(f"neural network sentiment is {nn_based[0]} (confidence {nn_based[1]}).")
    return " ".join(parts), {"rule_based": rule_based, "nn_based": nn_based}


def build_prediction_doc(cur, symbol):
    cur.execute(
        "SELECT current_price, predicted_price, predicted_change, predicted_direction "
        "FROM price_predictions WHERE symbol = %s ORDER BY predicted_at DESC LIMIT 1;", (symbol,)
    )
    lstm = cur.fetchone()

    cur.execute(
        "SELECT predicted_dir, confidence, prob_up, prob_down "
        "FROM price_direction_predictions WHERE symbol = %s ORDER BY predicted_at DESC LIMIT 1;", (symbol,)
    )
    nn_dir = cur.fetchone()

    if not lstm and not nn_dir:
        return None

    parts = [f"Price prediction for {symbol}:"]
    if lstm:
        cur_p, pred_p, pred_change, pred_dir = lstm
        parts.append(
            f"LSTM model predicts price moving from ${cur_p} to ${pred_p} "
            f"({pred_change}%, direction: {pred_dir})."
        )
    if nn_dir:
        direction, confidence, prob_up, prob_down = nn_dir
        parts.append(
            f"Neural network direction classifier predicts {direction} "
            f"(confidence {confidence}, prob_up={prob_up}, prob_down={prob_down})."
        )
    return " ".join(parts), {"lstm": lstm, "nn_direction": nn_dir}


def build_performance_doc(cur, symbol):
    cur.execute(
        "SELECT cumulative_return, daily_rank FROM fct_stock_performance "
        "WHERE symbol = %s ORDER BY date DESC LIMIT 1;", (symbol,)
    )
    perf = cur.fetchone()

    cur.execute(
        "SELECT total_days, avg_daily_return, volatility, positive_days, negative_days "
        "FROM dim_symbol_stats WHERE symbol = %s;", (symbol,)
    )
    stats = cur.fetchone()

    if not perf and not stats:
        return None

    parts = [f"Historical performance for {symbol}:"]
    if perf:
        parts.append(f"cumulative return is {perf[0]}%, currently ranked #{perf[1]} among tracked symbols.")
    if stats:
        total_days, avg_return, vol, pos, neg = stats
        parts.append(
            f"Over {total_days} tracked days: average daily return {avg_return}%, "
            f"volatility {vol}, {pos} positive days vs {neg} negative days."
        )
    return " ".join(parts), {"perf": perf, "stats": stats}


SOURCE_BUILDERS = {
    "gold_symbol_snapshot": build_snapshot_doc,
    "sentiment": build_sentiment_doc,
    "predictions": build_prediction_doc,
    "performance": build_performance_doc,
}


def ingest():
    conn = get_connection()
    conn.autocommit = True
    cur = conn.cursor()

    symbols = get_symbols(cur)
    print(f"[rag_ingestion] Found {len(symbols)} symbols: {symbols}")

    total_inserted = 0
    for symbol in symbols:
        for source_table, builder in SOURCE_BUILDERS.items():
            result = builder(cur, symbol)
            if result is None:
                continue
            text, metadata = result

            try:
                embedding = get_embedding(text)
            except requests.RequestException as e:
                print(f"[rag_ingestion] WARNING: embedding failed for {symbol}/{source_table}: {e}")
                continue

            # Replace-not-append: σβήνουμε τα παλιά chunks αυτού του (symbol, source) πριν γράψουμε νέα
            cur.execute(
                "DELETE FROM document_chunks WHERE symbol = %s AND source_table = %s;",
                (symbol, source_table),
            )
            cur.execute(
                "INSERT INTO document_chunks (symbol, source_table, content, metadata, embedding) "
                "VALUES (%s, %s, %s, %s, %s::vector);",
                (symbol, source_table, text, json.dumps(metadata, default=str), embedding),
            )
            total_inserted += 1

    cur.close()
    conn.close()
    print(f"[rag_ingestion] Done. Inserted/refreshed {total_inserted} chunks at {datetime.utcnow()} UTC.")


if __name__ == "__main__":
    ingest()
