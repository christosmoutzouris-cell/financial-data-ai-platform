# FinSight AI

An end-to-end **financial data engineering + AI platform**, built from scratch as a self-directed learning project covering the full modern data stack: real-time streaming, orchestration, distributed processing, SQL transformations, machine learning, and LLM-powered retrieval-augmented generation (RAG) with autonomous agents.

> Built to learn Kafka, Spark, Airflow, dbt, PyTorch, vector databases, and LLM engineering — the technologies most in demand for Data/AI Engineer roles in Europe.

---

## Architecture

```
Yahoo Finance API
      │
      ▼
[Kafka Producer] ──► [Kafka] ──► [Kafka Consumer]
                                       │
                                       ▼
                              PostgreSQL (Bronze)
                                       │
                      Airflow DAG (nightly, weekdays)
                      ├── Spark: Bronze → Silver → Gold
                      ├── dbt: SQL transformations + tests
                      ├── Sentiment Analysis (rule-based + NN)
                      ├── Neural Networks (sentiment + price direction)
                      ├── LSTM price prediction + evaluation
                      ├── RAG ingestion → pgvector (document_chunks)
                      └── LLM reports (Ollama / Llama 3.2) + RAG answer
                                       │
                                       ▼
                        FastAPI REST API (:8088)
                        ├── CRUD endpoints (symbols, prices, sentiment, predictions)
                        ├── /rag/query, /rag/query/{symbol}  — RAG Q&A
                        └── /agent/query                     — LangGraph tool-using agent
```

---

## Features

- **Real-time streaming** — Kafka producer/consumer pipeline pulling live prices via `yfinance`
- **Orchestration** — Airflow DAGs with retries, dependencies, and nightly scheduling
- **Medallion architecture** — Bronze → Silver → Gold layers in Spark
- **SQL transformations** — dbt models, tests, and auto-generated documentation
- **Machine learning** — LSTM price prediction, feedforward NN for price direction, NN + rule-based sentiment classifiers
- **Local LLM reports** — Ollama (Llama 3.2) generates natural-language financial summaries, entirely offline
- **RAG (Retrieval-Augmented Generation)** — pgvector-backed semantic search over the platform's own data (snapshots, sentiment, predictions, historical performance), with symbol-scoped queries
- **LLM sentiment + recommendation** — few-shot RAG-guided sentiment classification (BUY/SELL/HOLD) with full explainability (matched examples stored per decision)
- **LoRA fine-tuning** — a small local model (Qwen2.5-0.5B) fine-tuned on FinSight's own sentiment data, distilling the few-shot RAG behavior into model weights for faster, retrieval-free batch inference
- **Multi-indicator technical signals** — RSI, MACD, and Bollinger Bands computed alongside moving averages, combined into a composite BUY/SELL/HOLD voting system
- **Kubernetes deployment** — the FastAPI service running on a real (local) Kubernetes cluster via Minikube, with self-healing and horizontal scaling
- **Databricks pipeline** — an independent Medallion pipeline (Bronze/Silver/Gold) in Databricks Community Edition, orchestrated via both a Databricks Job and a declarative Delta Live Tables pipeline, with MLflow experiment tracking and SQL Alerts
- **Agentic AI** — a LangGraph ReAct agent that dynamically chooses which tool to call (snapshot lookup, semantic search, or symbol listing) based on the question, instead of following a fixed pipeline
- **REST API** — FastAPI with automatic Swagger/OpenAPI docs

---

## Tech Stack

| Layer | Technology |
|---|---|
| Streaming | Apache Kafka |
| Orchestration | Apache Airflow |
| Distributed processing | Apache Spark |
| Transformations | dbt |
| Database | PostgreSQL + pgvector |
| ML | PyTorch (LSTM, feedforward NN) |
| LLM | Ollama (Llama 3.2), nomic-embed-text |
| Agents | LangGraph, LangChain |
| Fine-tuning | PyTorch, HuggingFace Transformers, PEFT (LoRA) |
| Orchestration (cloud) | Kubernetes (Minikube) |
| Data platform (cloud) | Databricks (Delta Lake, Delta Live Tables, MLflow, SQL Alerts) |
| API | FastAPI |
| Containerization | Docker Compose |

---

## Project Structure

```
finsight-ai/
├── producer/               # Kafka producer (pulls yfinance data)
├── consumer/                # Kafka consumer (writes to Postgres)
├── spark_jobs/               # bronze_to_silver.py, silver_to_gold.py
├── dbt/                      # SQL models, tests, docs
├── ai/
│   ├── sentiment/            # rule-based + NN sentiment
│   ├── lstm/                  # LSTM price prediction
│   ├── neural_networks/        # sentiment NN + price direction NN
│   ├── llm/                    # LLM reports + RAG answer generation
│   ├── rag/                    # RAG ingestion (pgvector embeddings)
│   ├── agent/                  # standalone LangGraph agent (test script)
│   ├── llm_sentiment/           # RAG-assisted sentiment + BUY/SELL/HOLD
│   └── lora/                    # LoRA fine-tuning (Qwen2.5-0.5B)
├── api/                       # FastAPI REST API (incl. RAG + agent endpoints)
├── dags/                      # Airflow DAGs
├── init-db/                   # Postgres init scripts
└── docker-compose.yml
```

---

## Getting Started

### Prerequisites

- Docker Desktop (with sufficient memory allocated — 6GB+ recommended)
- On Windows: WSL2 backend enabled
- `.env` file with your own credentials (see `.env.example` if provided, or the variables list below)

### First-time setup

```bash
# Mac/Linux
./setup-env.sh
docker compose up -d
./setup.sh

# Windows (PowerShell)
.\setup-env.ps1
docker compose up -d
.\setup.ps1
```

### Regular startup (after a restart)

```bash
docker compose up -d
# wait ~2 minutes for all services to become healthy
# open http://localhost:8081 to manually trigger the DAG if desired
```

### Required `.env` variables

```dotenv
POSTGRES_USER=finsight
POSTGRES_PASSWORD=your_password_here
POSTGRES_DB=finsight_db
POSTGRES_PORT=5433

KAFKA_BROKER=kafka:9092
KAFKA_TOPIC=stock_prices

SYMBOLS=AAPL,MSFT,GOOGL,AMZN,NVDA,TSLA
POLL_INTERVAL_SECONDS=10
```

> ⚠️ `.env` is git-ignored — never commit real credentials.

---

## Service URLs

| Service | URL |
|---|---|
| Kafka UI | http://localhost:8080 |
| Airflow UI | http://localhost:8081 (admin/admin123) |
| Spark UI | http://localhost:8082 |
| dbt docs | http://localhost:8083 |
| FastAPI Swagger | http://localhost:8088/docs |
| Ollama | http://localhost:11434 |

---

## API Endpoints

```
GET  /                       health check
GET  /symbols                active symbols
POST /symbols                add a new symbol
DELETE /symbols/{symbol}     deactivate a symbol
GET  /prices/{symbol}        latest prices + snapshot
GET  /sentiment/{symbol}     rule-based + NN sentiment
GET  /predictions/{symbol}   LSTM + NN predictions + accuracy
GET  /report/{symbol}        LLM-generated report (incl. RAG answer)
GET  /dashboard              consolidated view across all symbols

POST /rag/query               RAG Q&A across all symbols
POST /rag/query/{symbol}      RAG Q&A scoped to one symbol
POST /agent/query             LangGraph agent — dynamic tool selection
GET  /llm-sentiment/{symbol}  LLM sentiment + BUY/SELL/HOLD, with explainability
```

Example:
```bash
curl -X POST http://localhost:8088/rag/query/AAPL \
  -H "Content-Type: application/json" \
  -d '{"question": "How is AAPL performing overall?"}'
```

Full interactive documentation: **http://localhost:8088/docs**

---

## Database Tables

```sql
-- Streaming (Bronze/Silver/Gold)
stock_prices                  -- Bronze: raw Kafka ticks
stock_prices_silver            -- Silver: cleaned + MA5/MA20
gold_daily_metrics              -- Gold: daily OHLCV aggregation
gold_symbol_snapshot             -- Gold: latest price + signals

-- Batch
daily_stock_summary              -- daily OHLCV from Airflow

-- dbt marts
fct_stock_performance             -- cumulative return, volatility, rank
dim_symbol_stats                   -- aggregate stats per symbol

-- AI/ML
sentiment_scores                    -- rule-based sentiment
sentiment_nn_scores                  -- NN sentiment
price_predictions                     -- LSTM predictions + evaluation
price_direction_predictions            -- NN direction predictions
llm_reports                             -- LLM reports + RAG answer column

-- RAG
document_chunks                          -- pgvector embeddings for retrieval

-- Config
watched_symbols                           -- active symbols (source of truth)
```

---

## Running on a different machine (e.g. Mac)

This project runs identically on Mac, Linux, and Windows/WSL2 via Docker Compose, with a few platform notes:

- **Apple Silicon (M1/M2/M3):** all images used here (`postgres`/`pgvector`, `apache/spark`, `confluentinc/cp-kafka`, `ollama/ollama`) publish multi-arch or ARM64-compatible builds. The Kafka image is pinned to `platform: linux/amd64` in `docker-compose.yml`, so it runs under Rosetta emulation on Apple Silicon — functional, but slightly slower than native. Ensure "Use Rosetta for x86/amd64 emulation" is enabled in Docker Desktop settings.
- **Shell scripts:** `setup.sh`/`setup-env.sh` are for Mac/Linux; the `.ps1` equivalents are Windows-only. Use the right pair for your OS.
- **Line endings:** if scripts were edited on Windows, ensure they use LF (not CRLF) line endings before running on Mac — `bad interpreter` errors are usually a line-ending issue. `git config --global core.autocrlf input` on Mac/Linux prevents this.
- **`.env` file:** not tracked in git — copy it manually to the new machine (e.g. via a password manager or secure channel), or recreate it from the template above.
- **Docker socket path:** Airflow's scheduler/webserver mount `/var/run/docker.sock` to run sibling containers — this path is standard on Mac's Docker Desktop too, no changes needed.
- **Ports:** if `5433`, `8080-8083`, `8088`, `9092`, `11434`, or `29092` are already in use on the new machine, adjust the `ports:` mappings in `docker-compose.yml` or the corresponding `.env` values.

---

## Roadmap

- [x] Kafka streaming pipeline
- [x] Airflow orchestration
- [x] Spark Medallion architecture
- [x] dbt transformations + tests
- [x] Sentiment analysis (rule-based + NN)
- [x] LSTM price prediction
- [x] Neural network price direction
- [x] LLM-generated reports (Ollama/Llama 3.2)
- [x] RAG pipeline (pgvector + semantic search)
- [x] LangGraph tool-using agent
- [x] LoRA fine-tuning (Qwen2.5-0.5B, distilled from RAG-assisted sentiment)
- [x] Multi-indicator technical signals (RSI, MACD, Bollinger Bands, composite BUY/SELL/HOLD)
- [x] Kubernetes deployment (Minikube — FastAPI, self-healing, scaling)
- [x] Databricks pipeline (Medallion + Jobs + Delta Live Tables + MLflow + SQL Alerts)
- [ ] Power BI dashboard
- [ ] AWS Bedrock / LLMOps

---

## License

Personal learning project — not licensed for production use.
