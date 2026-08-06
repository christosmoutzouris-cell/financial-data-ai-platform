"""
FinSight AI — LoRA Training Data Export
=========================================
Μαζεύει training data ΑΠΟ ΤΑ ΔΙΚΑ ΜΑΣ δεδομένα (δεν κατεβάζουμε εξωτερικό
dataset) — συνδυάζει:
  1. sentiment_examples (40 curated φράσεις, ήδη labeled)
  2. llm_sentiment_analysis (πραγματικά headlines με ήδη σωστή κρίση,
     βγαλμένη από το RAG-assisted sentiment script)

Κάθε training example είναι ένα (prompt, completion) ζευγάρι:
  prompt:     "Classify this financial headline: {headline}"
  completion: {"sentiment": "...", "recommendation": "..."}

Ο ΣΚΟΠΟΣ: το fine-tuned μοντέλο να μάθει να απαντάει ΣΩΣΤΑ χωρίς few-shot
παραδείγματα στο prompt — η γνώση "μεταναστεύει" από το retrieval context
μέσα στα ίδια τα weights του μοντέλου.
"""

import os
import json
import psycopg2

DB_HOST = os.getenv("DB_HOST", "finsight-postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "finsight_db")
DB_USER = os.getenv("POSTGRES_USER", "finsight")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

OUTPUT_PATH = "/app/training_data.jsonl"


def get_connection():
    return psycopg2.connect(
        host=DB_HOST, port=DB_PORT, dbname=DB_NAME,
        user=DB_USER, password=DB_PASSWORD,
    )


def export_data():
    conn = get_connection()
    cur = conn.cursor()
    examples = []

    # --- Πηγή 1: curated sentiment_examples (η φράση δεν έχει recommendation,
    # οπότε παράγουμε ένα λογικό recommendation από το label: POSITIVE->BUY,
    # NEGATIVE->SELL, NEUTRAL->HOLD — απλός, ντετερμινιστικός κανόνας) ---
    cur.execute("SELECT phrase, label FROM sentiment_examples;")
    label_to_rec = {"POSITIVE": "BUY", "NEGATIVE": "SELL", "NEUTRAL": "HOLD"}
    for phrase, label in cur.fetchall():
        examples.append({
            "prompt": f"Classify this financial headline: {phrase}",
            "completion": json.dumps({
                "sentiment": label,
                "recommendation": label_to_rec.get(label, "HOLD"),
            }),
        })

    # --- Πηγή 2: πραγματικά analyzed headlines (έχουν ήδη sentiment +
    # recommendation από το LLM-assisted script, άρα πιο "ρεαλιστικά" ---
    cur.execute("""
        SELECT DISTINCT ON (headline) headline, sentiment, recommendation
        FROM llm_sentiment_analysis
        WHERE sentiment IS NOT NULL AND recommendation IS NOT NULL;
    """)
    for headline, sentiment, recommendation in cur.fetchall():
        examples.append({
            "prompt": f"Classify this financial headline: {headline}",
            "completion": json.dumps({
                "sentiment": sentiment,
                "recommendation": recommendation,
            }),
        })

    cur.close()
    conn.close()

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        for ex in examples:
            f.write(json.dumps(ex) + "\n")

    print(f"[export_training_data] Wrote {len(examples)} examples to {OUTPUT_PATH}")


if __name__ == "__main__":
    export_data()
