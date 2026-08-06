"""
FinSight AI — Seed Sentiment Examples
======================================
Γεμίζει τον πίνακα sentiment_examples με μια curated λίστα χαρακτηριστικών
χρηματοοικονομικών φράσεων (θετικές/αρνητικές/ουδέτερες), το καθεμιά με
embedding. Αυτός ο πίνακας είναι το "skills material" μας — αντί για φάκελο
με .md αρχεία, έχουμε labeled παραδείγματα που ανακτώνται δυναμικά (RAG) και
δίνονται σαν few-shot context στο LLM πριν κρίνει ένα νέο headline.

Τρέξε το ΜΙΑ ΦΟΡΑ (ή ξανά όποτε προσθέσεις νέες φράσεις — έχει ON CONFLICT
DO NOTHING ώστε να μην διπλασιάζει existing εγγραφές).

Για να προσθέσεις τις δικές σου φράσεις αργότερα: πρόσθεσε γραμμές στο
EXAMPLES παρακάτω, ή απευθείας μέσω SQL INSERT (θα χρειαστεί να υπολογίσεις
το embedding ξεχωριστά — δες get_embedding() παρακάτω για το πώς).
"""

import os
import psycopg2
import requests

DB_HOST = os.getenv("DB_HOST", "finsight-postgres")
DB_PORT = os.getenv("DB_PORT", "5432")
DB_NAME = os.getenv("POSTGRES_DB", "finsight_db")
DB_USER = os.getenv("POSTGRES_USER", "finsight")
DB_PASSWORD = os.getenv("POSTGRES_PASSWORD")

OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://finsight-ollama:11434")
EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")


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


# (phrase, label, category) — label: POSITIVE / NEGATIVE / NEUTRAL
EXAMPLES = [
    # Earnings
    ("Company beats earnings expectations by a wide margin", "POSITIVE", "earnings"),
    ("Revenue misses analyst estimates for the third straight quarter", "NEGATIVE", "earnings"),
    ("Quarterly results came in line with consensus forecasts", "NEUTRAL", "earnings"),
    ("Profit margins expand on stronger-than-expected demand", "POSITIVE", "earnings"),
    ("Earnings fall short as costs rise faster than revenue", "NEGATIVE", "earnings"),
    # Guidance
    ("Company raises full-year guidance citing strong momentum", "POSITIVE", "guidance"),
    ("Management cuts forward guidance amid weakening demand", "NEGATIVE", "guidance"),
    ("Company reiterates previous guidance, no major changes", "NEUTRAL", "guidance"),
    ("Issues a profit warning ahead of scheduled earnings report", "NEGATIVE", "guidance"),
    # Buybacks / dividends
    ("Board approves a new multi-billion dollar share buyback program", "POSITIVE", "capital_return"),
    ("Company announces dividend increase for the fifth consecutive year", "POSITIVE", "capital_return"),
    ("Suspends dividend payments to preserve cash", "NEGATIVE", "capital_return"),
    # M&A
    ("Announces acquisition expected to be accretive to earnings", "POSITIVE", "m&a"),
    ("Merger deal collapses after regulatory pushback", "NEGATIVE", "m&a"),
    ("Completes previously announced acquisition as planned", "NEUTRAL", "m&a"),
    # Regulatory / legal
    ("Faces new antitrust investigation from regulators", "NEGATIVE", "regulatory"),
    ("Settles long-running lawsuit for an undisclosed amount", "NEUTRAL", "regulatory"),
    ("Wins favorable ruling, clearing path for expansion", "POSITIVE", "regulatory"),
    ("Regulators approve merger without conditions", "POSITIVE", "regulatory"),
    # Layoffs / restructuring
    ("Announces significant workforce reduction as part of restructuring", "NEGATIVE", "layoffs"),
    ("Plans to hire aggressively to support growth initiatives", "POSITIVE", "layoffs"),
    ("Restructuring plan on track, cost savings ahead of schedule", "NEUTRAL", "layoffs"),
    # Product / innovation
    ("Unveils breakthrough product ahead of competitors", "POSITIVE", "product"),
    ("Delays flagship product launch due to technical issues", "NEGATIVE", "product"),
    ("Recalls product over safety concerns", "NEGATIVE", "product"),
    ("Reports record demand for newly launched product line", "POSITIVE", "product"),
    # Market / analyst reaction
    ("Analysts upgrade stock citing improved growth outlook", "POSITIVE", "market_reaction"),
    ("Analysts downgrade rating amid valuation concerns", "NEGATIVE", "market_reaction"),
    ("Stock trades flat after in-line earnings report", "NEUTRAL", "market_reaction"),
    ("Shares surge to all-time high following strong results", "POSITIVE", "market_reaction"),
    ("Shares plunge after disappointing guidance", "NEGATIVE", "market_reaction"),
    # Leadership
    ("Appoints new CEO with strong track record in the industry", "POSITIVE", "leadership"),
    ("CEO resigns abruptly amid internal disagreements", "NEGATIVE", "leadership"),
    ("Announces planned leadership transition, effective next year", "NEUTRAL", "leadership"),
    # Macro / sector
    ("Benefits from favorable industry tailwinds this quarter", "POSITIVE", "macro"),
    ("Faces headwinds from rising input costs and weak consumer spending", "NEGATIVE", "macro"),
    ("Sector remains stable with no major shifts in demand", "NEUTRAL", "macro"),
    # Financial health
    ("Reports record-low debt levels and strong free cash flow", "POSITIVE", "financial_health"),
    ("Credit rating downgraded over rising leverage concerns", "NEGATIVE", "financial_health"),
    ("Maintains stable balance sheet with no major changes", "NEUTRAL", "financial_health"),
]


def seed():
    conn = get_connection()
    conn.autocommit = True
    cur = conn.cursor()

    cur.execute("""
        CREATE TABLE IF NOT EXISTS sentiment_examples (
            id BIGSERIAL PRIMARY KEY,
            phrase TEXT NOT NULL UNIQUE,
            label VARCHAR(10) NOT NULL,
            category VARCHAR(30),
            embedding vector(768),
            created_at TIMESTAMPTZ DEFAULT NOW()
        );
    """)
    cur.execute("""
        CREATE INDEX IF NOT EXISTS idx_sentiment_examples_embedding
        ON sentiment_examples USING hnsw (embedding vector_cosine_ops);
    """)

    inserted = 0
    for phrase, label, category in EXAMPLES:
        embedding = get_embedding(phrase)
        cur.execute("""
            INSERT INTO sentiment_examples (phrase, label, category, embedding)
            VALUES (%s, %s, %s, %s::vector)
            ON CONFLICT (phrase) DO NOTHING;
        """, (phrase, label, category, embedding))
        if cur.rowcount:
            inserted += 1

    cur.close()
    conn.close()
    print(f"[seed_examples] Done. Inserted {inserted} new examples "
          f"(out of {len(EXAMPLES)} total in the list).")


if __name__ == "__main__":
    seed()
