"""
FinSight AI — LoRA Sentiment Analysis (Airflow batch task)
==============================================================
Batch εναλλακτική του llm_sentiment.py: αντί να καλεί το Ollama με few-shot
RAG context, φορτώνει το ΤΟΠΙΚΟ fine-tuned μοντέλο (base + LoRA adapter,
ήδη ψημένο μέσα στο image) και κάνει inference απευθείας. Πιο γρήγορο ανά
headline (καμία retrieval + κανένα HTTP call σε άλλο container), αλλά
απαιτεί το μοντέλο να φορτωθεί στη μνήμη μία φορά στην αρχή του script.

Χρησιμοποιεί το ΙΔΙΟ system prompt (με ρητό JSON schema) που χρησιμοποιήθηκε
και στο training — αυτό είναι σημαντικό: το μοντέλο έμαθε να απαντάει σε αυτό
το ΣΥΓΚΕΚΡΙΜΕΝΟ prompt format, όχι σε οποιοδήποτε prompt.
"""

import os
import json
import torch
import psycopg2
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

DB_HOST = os.getenv("DB_HOST", "finsight-postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "finsight_db")
DB_USER = os.getenv("POSTGRES_USER", "finsight")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ADAPTER_PATH = "/app/lora_adapter"

SYSTEM_PROMPT = (
    'You are a financial sentiment classifier. Respond with ONLY a JSON object: '
    '{"sentiment": "POSITIVE|NEGATIVE|NEUTRAL", "recommendation": "BUY|SELL|HOLD"}'
)


def get_connection():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASSWORD,
    )


def load_model():
    print(f"[lora_sentiment] Loading base model {BASE_MODEL} ...")
    tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)
    base_model = AutoModelForCausalLM.from_pretrained(BASE_MODEL, torch_dtype=torch.float32)
    print(f"[lora_sentiment] Loading LoRA adapter from {ADAPTER_PATH} ...")
    model = PeftModel.from_pretrained(base_model, ADAPTER_PATH)
    model.eval()
    return model, tokenizer


def classify(model, tokenizer, headline: str) -> dict | None:
    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": f"Classify this financial headline: {headline}"},
    ]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    with torch.no_grad():
        output = model.generate(**inputs, max_new_tokens=60, do_sample=False)
    raw = tokenizer.decode(output[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()

    start, end = raw.find("{"), raw.rfind("}")
    if start == -1 or end == -1:
        print(f"[lora_sentiment] WARNING: no JSON in output for {headline!r}: {raw!r}")
        return None
    try:
        return json.loads(raw[start:end + 1])
    except json.JSONDecodeError as e:
        print(f"[lora_sentiment] WARNING: bad JSON for {headline!r}: {e} - raw: {raw!r}")
        return None


def get_recent_headlines(cur, limit_per_symbol: int = 3) -> list[tuple]:
    cur.execute("""
        SELECT DISTINCT ON (symbol, headline) symbol, headline
        FROM sentiment_scores
        ORDER BY symbol, headline, analyzed_at DESC
        LIMIT %s;
    """, (limit_per_symbol * 10,))
    rows = cur.fetchall()
    seen, filtered = {}, []
    for symbol, headline in rows:
        c = seen.get(symbol, 0)
        if c < limit_per_symbol:
            filtered.append((symbol, headline))
            seen[symbol] = c + 1
    return filtered


def save_results(cur, results: list[dict]):
    cur.execute("""
        CREATE TABLE IF NOT EXISTS lora_sentiment_analysis (
            id BIGSERIAL PRIMARY KEY,
            symbol VARCHAR(10) NOT NULL,
            headline TEXT NOT NULL,
            sentiment VARCHAR(10),
            recommendation VARCHAR(10),
            model VARCHAR(50) DEFAULT 'qwen2.5-0.5b-lora',
            analyzed_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    for r in results:
        cur.execute("""
            INSERT INTO lora_sentiment_analysis (symbol, headline, sentiment, recommendation)
            VALUES (%s, %s, %s, %s);
        """, (r["symbol"], r["headline"], r.get("sentiment"), r.get("recommendation")))


def main():
    model, tokenizer = load_model()

    conn = get_connection()
    cur = conn.cursor()
    headlines = get_recent_headlines(cur)
    print(f"[lora_sentiment] Analyzing {len(headlines)} headlines...")

    results = []
    for symbol, headline in headlines:
        result = classify(model, tokenizer, headline)
        if result:
            result["symbol"] = symbol
            result["headline"] = headline
            print(f"[lora_sentiment] {symbol}: {result.get('sentiment')} -> {result.get('recommendation')}")
            results.append(result)

    save_results(cur, results)
    conn.commit()
    cur.close()
    conn.close()
    print(f"[lora_sentiment] Done. Saved {len(results)} analyses.")


if __name__ == "__main__":
    main()
