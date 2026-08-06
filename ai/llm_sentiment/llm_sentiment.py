"""
FinSight AI — LLM Sentiment + Recommendation (RAG-assisted)
=============================================================
Δεύτερο, παράλληλο κανάλι sentiment analysis — πιο "έξυπνο" από το
rule-based (keyword matching), αλλά πιο αργό (χρειάζεται LLM call ανά
headline). ΔΕΝ αντικαθιστά το υπάρχον sentiment_scores/sentiment_nn_scores.

Τι κάνει:
1. Διαβάζει πρόσφατα headlines από το ήδη υπάρχον sentiment_scores table
   (δεν ξαναφτιάχνουμε headline-fetching λογική — ήδη υπάρχει)
2. Για κάθε headline: embed → pgvector similarity search στο
   sentiment_examples → βρίσκει τα 5 πιο "κοντινά" labeled παραδείγματα
3. Δίνει αυτά τα 5 παραδείγματα σαν few-shot context στο Llama 3.2,
   μαζί με το headline, και ζητάει: sentiment + confidence +
   recommendation (BUY/SELL/HOLD) + σύντομη αιτιολόγηση, σε JSON
4. Αποθηκεύει στο νέο πίνακα llm_sentiment_analysis
"""

import os
import json
import psycopg2
import requests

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


def call_ollama(prompt: str) -> str:
    resp = requests.post(
        f"{OLLAMA_HOST}/api/generate",
        json={
            "model": GEN_MODEL, "prompt": prompt, "stream": False,
            "options": {"temperature": 0.2},
        },
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["response"].strip()


def get_recent_headlines(cur, limit_per_symbol: int = 3) -> list[tuple]:
    """Παίρνει τα πιο πρόσφατα, μοναδικά headlines ανά symbol από το ήδη
    υπάρχον sentiment_scores table (δεν ξαναφτιάχνουμε fetching λογική)."""
    cur.execute("""
        SELECT DISTINCT ON (symbol, headline) symbol, headline
        FROM sentiment_scores
        ORDER BY symbol, headline, analyzed_at DESC
        LIMIT %s;
    """, (limit_per_symbol * 10,))  # χοντρικό cap, θα φιλτραριστεί παρακάτω
    return cur.fetchall()


def get_few_shot_examples(cur, headline_embedding, top_k: int = 5) -> list[tuple]:
    """pgvector similarity search πάνω στο sentiment_examples — αυτό ΕΙΝΑΙ
    το 'skills material' μας: labeled παραδείγματα ανακτημένα δυναμικά."""
    cur.execute("""
        SELECT phrase, label
        FROM sentiment_examples
        ORDER BY embedding <=> %s::vector
        LIMIT %s;
    """, (headline_embedding, top_k))
    return cur.fetchall()


def build_prompt(headline: str, symbol: str, examples: list[tuple]) -> str:
    examples_text = "\n".join(f'- "{phrase}" -> {label}' for phrase, label in examples)

    return f"""You are a financial sentiment analyst. Classify the sentiment of the
headline below, and give a trading recommendation based ONLY on this headline's tone
(not general investment advice).

Here are similar labeled examples to guide your judgment:
{examples_text}

Headline about {symbol}: "{headline}"

Respond with ONLY a JSON object, no other text, in this exact format:
{{"sentiment": "POSITIVE|NEGATIVE|NEUTRAL", "confidence": 0.0-1.0, "recommendation": "BUY|SELL|HOLD", "reasoning": "one short sentence"}}"""


def parse_llm_json(raw: str) -> dict:
    """Robust-ish parsing: το LLM μπορεί να προσθέσει code fences ή κείμενο
    γύρω από το JSON παρά την οδηγία. Παίρνουμε το πρώτο { ... } block."""
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"No JSON object found in response: {raw!r}")
    return json.loads(raw[start:end + 1])


def analyze_headline(cur, symbol: str, headline: str):
    embedding = get_embedding(headline)
    examples = get_few_shot_examples(cur, embedding)
    prompt = build_prompt(headline, symbol, examples)

    raw = call_ollama(prompt)
    try:
        result = parse_llm_json(raw)
    except (ValueError, json.JSONDecodeError) as e:
        print(f"[llm_sentiment] WARNING: couldn't parse LLM output for "
              f"{symbol}/{headline!r}: {e} - raw: {raw!r}")
        return None

    result["symbol"] = symbol
    result["headline"] = headline
    # (ΝΕΟ) κρατάμε ποια παραδείγματα χρησιμοποιήθηκαν, για explainability
    result["matched_examples"] = [
        {"phrase": phrase, "label": label} for phrase, label in examples
    ]
    return result


def save_results(cur, results: list[dict]):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS llm_sentiment_analysis (
            id BIGSERIAL PRIMARY KEY,
            symbol VARCHAR(10) NOT NULL,
            headline TEXT NOT NULL,
            sentiment VARCHAR(10),
            confidence NUMERIC,
            recommendation VARCHAR(10),
            reasoning TEXT,
            matched_examples JSONB,
            model VARCHAR(50) DEFAULT 'llama3.2',
            analyzed_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    # IF NOT EXISTS ώστε να δουλέψει και σε ήδη υπάρχοντα table (χωρίς να
    # χρειαστεί να το σβήσεις/ξαναφτιάξεις)
    cur.execute("""
        ALTER TABLE llm_sentiment_analysis
        ADD COLUMN IF NOT EXISTS matched_examples JSONB;
    """)

    for r in results:
        cur.execute("""
            INSERT INTO llm_sentiment_analysis
                (symbol, headline, sentiment, confidence, recommendation,
                 reasoning, matched_examples)
            VALUES (%s, %s, %s, %s, %s, %s, %s);
        """, (
            r["symbol"], r["headline"],
            r.get("sentiment"), r.get("confidence"),
            r.get("recommendation"), r.get("reasoning"),
            json.dumps(r.get("matched_examples", [])),
        ))


def main():
    conn = get_connection()
    cur = conn.cursor()

    headlines = get_recent_headlines(cur)
    # Krata mono ta prwta 3 monadika headlines ana symbol
    seen_per_symbol = {}
    filtered = []
    for symbol, headline in headlines:
        count = seen_per_symbol.get(symbol, 0)
        if count < 3:
            filtered.append((symbol, headline))
            seen_per_symbol[symbol] = count + 1

    print(f"[llm_sentiment] Analyzing {len(filtered)} headlines...")

    results = []
    for symbol, headline in filtered:
        result = analyze_headline(cur, symbol, headline)
        if result:
            print(f"[llm_sentiment] {symbol}: {result.get('sentiment')} "
                  f"({result.get('confidence')}) -> {result.get('recommendation')} "
                  f"- {result.get('reasoning')}")
            results.append(result)

    save_results(cur, results)
    conn.commit()
    cur.close()
    conn.close()
    print(f"[llm_sentiment] Done. Saved {len(results)} analyses.")


if __name__ == "__main__":
    main()
