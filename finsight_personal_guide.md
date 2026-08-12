# FinSight AI — Προσωπικός Οδηγός
**Data Engineer: Christos Moutzouris**
*Τελευταία ενημέρωση: Αύγουστος 2026*

---

## Τι είναι το FinSight AI

Ένα **end-to-end financial data engineering platform** που φτιάχτηκε από το μηδέν ως self-directed learning project. Καλύπτει ολόκληρο το data pipeline lifecycle: από real-time streaming δεδομένων μέχρι AI-powered insights, RAG, agents, με orchestration, transformations, neural networks και LLM reports.

**Γιατί το έφτιαξα**: Να μάθω πρακτικά Kafka, Spark, Airflow, dbt, PyTorch, vector databases, RAG και LLM agents — τεχνολογίες που ζητούνται σε Data/AI Engineer roles στην Ευρώπη.

---

## Αρχιτεκτονική Overview

```
Yahoo Finance API
      ↓
[Kafka Producer] → [Kafka] → [Kafka Consumer]
                                    ↓
                             PostgreSQL (Bronze) + pgvector
                                    ↓
                    Airflow DAG (κάθε βράδυ 21:30 UTC)
                    ├── Spark: Bronze → Silver → Gold
                    ├── dbt: SQL transformations + tests
                    ├── Sentiment Analysis (rule-based)
                    ├── Neural Networks (sentiment + price direction)
                    ├── LSTM Price Prediction
                    ├── RAG Ingestion (pgvector embeddings)
                    └── LLM Reports (Ollama/Llama 3.2) + RAG answer
                                    ↓
                             FastAPI REST API (:8088)
                             ├── CRUD endpoints
                             ├── RAG Q&A endpoints
                             └── LangGraph Agent endpoint
```

---

## Phase 1 — Apache Kafka (Streaming)

### Τι είναι
Το **Apache Kafka** είναι ένα distributed message streaming platform. Σκέψου το σαν ταχυδρομείο υψηλής απόδοσης: ο αποστολέας (producer) βάζει μηνύματα σε ένα "γραμματοκιβώτιο" (topic), και ο παραλήπτης (consumer) τα παίρνει με τη σειρά.

### Γιατί το χρησιμοποιούμε
- **Real-time data**: τιμές μετοχών κάθε 10 δευτερόλεπτα
- **Decoupling**: ο producer δεν ξέρει τίποτα για τον consumer
- **Durability**: τα messages αποθηκεύονται — αν πέσει ο consumer, δεν χάνονται

### Τι κάνει στο FinSight
```
Producer (Python)
  → τραβάει τιμές από Yahoo Finance API (yfinance)
  → στέλνει JSON messages στο Kafka topic "stock_prices"
  → κάθε 10 δευτερόλεπτα, 6 symbols (AAPL, MSFT, GOOGL, AMZN, NVDA, TSLA)

Kafka Broker
  → αποθηκεύει τα messages σε partitions
  → διατηρεί ordering ανά symbol (key-based partitioning)

Consumer (Python)
  → διαβάζει από το topic
  → γράφει στη PostgreSQL (πίνακας stock_prices)
  → batch inserts κάθε 5 messages για απόδοση
```

### Βασικές έννοιες
- **Topic**: κανάλι μηνυμάτων (π.χ. "stock_prices")
- **Partition**: παράλληλα τμήματα ενός topic
- **Offset**: η θέση ενός message στο partition
- **Consumer Group**: ομάδα consumers που μοιράζονται partitions
- **event_time vs ingested_at**: πότε συνέβη vs πότε καταγράφηκε

### Πώς να ελέγξεις
```bash
# Kafka UI
http://localhost:8080 → Topics → stock_prices → Messages

# PostgreSQL
docker exec finsight-postgres psql -U finsight -d finsight_db \
  -c "SELECT symbol, price, ingested_at FROM stock_prices ORDER BY ingested_at DESC LIMIT 5;"
```

### Containers
- `finsight-zookeeper`: συντονίζει τον Kafka broker
- `finsight-kafka`: ο broker
- `finsight-kafka-ui`: web UI (port 8080)
- `finsight-producer`: Python script που στέλνει data
- `finsight-consumer`: Python script που λαμβάνει και αποθηκεύει

---

## Phase 2 — Apache Airflow (Orchestration)

### Τι είναι
Το **Apache Airflow** είναι ένα workflow orchestration platform. Φτιάχνεις DAGs (Directed Acyclic Graphs) — flowcharts εργασιών που εκτελούνται αυτόματα σε συγκεκριμένη ώρα.

### Γιατί το χρησιμοποιούμε
- **Scheduling**: εκτέλεση pipeline κάθε βράδυ αυτόματα
- **Dependencies**: task B τρέχει μόνο αν πετύχει το task A
- **Monitoring**: βλέπεις live αν κάθε task πέτυχε ή απέτυχε
- **Retry logic**: αν αποτύχει, ξαναπροσπαθεί αυτόματα

### Τι κάνει στο FinSight
```
DAG: spark_medallion_pipeline
  ├── fix_spark_permissions      → διορθώνει permissions
  ├── cleanup_old_data           → διαγράφει παλιά δεδομένα
  ├── update_yfinance            → αναβαθμίζει το library
  ├── bronze_to_silver           → Spark transformation
  ├── silver_to_gold             → Spark aggregation
  ├── dbt_run                    → SQL models + tests
  ├── sentiment_analysis         → rule-based sentiment
  ├── nn_sentiment               → Neural Network sentiment
  ├── nn_price_direction         → Neural Network direction
  ├── lstm_prediction            → LSTM price forecast
  ├── lstm_evaluate_predictions  → αξιολόγηση predictions
  ├── rag_ingestion              → (ΝΕΟ) γεμίζει το document_chunks
  ├── llm_reports                → LLM reports + RAG answer column
  └── data_quality_report        → τελικό report
```

**Σημαντικό — σειρά εξαρτήσεων**: το `rag_ingestion` τρέχει **πριν** το `llm_reports`, ώστε τα raw δεδομένα (snapshot, sentiment, predictions, performance) να είναι ήδη embedded στο `document_chunks` όταν το `llm_reports.py` κάνει το δικό του RAG retrieval για τη στήλη `rag_answer`.

### Βασικές έννοιες
- **DAG**: Directed Acyclic Graph — το workflow
- **Task**: ένα βήμα του DAG
- **Operator**: τύπος task (PythonOperator, BashOperator κλπ)
- **XCom**: επικοινωνία δεδομένων μεταξύ tasks
- **Schedule**: cron expression για αυτόματη εκτέλεση

### Πώς να ελέγξεις
```
http://localhost:8081 (admin/admin123)
→ DAGs → spark_medallion_pipeline → Graph view
```

### Containers
- `finsight-airflow-db`: PostgreSQL για Airflow metadata
- `finsight-airflow-init`: αρχικοποίηση (τρέχει μια φορά)
- `finsight-airflow-webserver`: UI (port 8081)
- `finsight-airflow-scheduler`: εκτελεί τα DAGs

---

## Phase 3 — Apache Spark (Medallion Architecture)

### Τι είναι
Το **Apache Spark** είναι ένα distributed computing framework για επεξεργασία μεγάλου όγκου δεδομένων. Τρέχει παράλληλα σε πολλούς "workers" και είναι 100x πιο γρήγορο από MapReduce.

### Γιατί το χρησιμοποιούμε
- **Scale**: μπορεί να επεξεργαστεί terabytes δεδομένων
- **Transformations**: καθαρισμός, enrichment, aggregations
- **Medallion Architecture**: industry standard pattern

### Medallion Architecture
```
Bronze Layer (raw data)
  → stock_prices (ακριβώς όπως ήρθαν από Kafka)
  → "source of truth" — ποτέ δεν αλλάζουμε αυτά

Silver Layer (cleaned + enriched)
  → stock_prices_silver
  → καθαρά δεδομένα + MA5, MA20, pct_change, price_change
  → duplicates removed, nulls handled

Gold Layer (aggregated + business-ready)
  → gold_daily_metrics: OHLCV aggregation ανά ημέρα
  → gold_symbol_snapshot: τελευταία τιμή κάθε symbol με signals
  → έτοιμο για dashboard και AI
```

### Τι κάνει κάθε job
```python
# bronze_to_silver.py
1. Διαβάζει από stock_prices (Bronze)
2. Καθαρίζει: φιλτράρει price > 0, volume > 0
3. Αφαιρεί duplicates
4. Υπολογίζει Moving Averages (MA5, MA20) με Window Functions
5. Υπολογίζει price_change και pct_change
6. Γράφει στο stock_prices_silver (Silver)

# silver_to_gold.py
1. Διαβάζει από stock_prices_silver (Silver)
2. Aggregation ανά ημέρα: OHLCV, volatility, tick_count
3. Latest snapshot: τελευταία τιμή + MA5 signal (BULLISH/BEARISH)
4. Γράφει στο gold_daily_metrics και gold_symbol_snapshot (Gold)
```

### Βασικές έννοιες
- **SparkSession**: το entry point
- **DataFrame**: distributed table (σαν pandas αλλά distributed)
- **Transformation**: lazy operation (δεν εκτελείται αμέσως)
- **Action**: trigger execution (count, write κλπ)
- **Window Function**: υπολογισμός πάνω σε ordered partitions
- **JDBC**: σύνδεση με PostgreSQL

### Πώς να ελέγξεις
```bash
# Spark UI
http://localhost:8082

# PostgreSQL
docker exec finsight-postgres psql -U finsight -d finsight_db \
  -c "SELECT symbol, price, ma5, ma20, ma5_signal FROM gold_symbol_snapshot;"
```

### Containers
- `finsight-spark-master`: ο "διευθυντής" που κατανέμει εργασίες
- `finsight-spark-worker`: εκτελεί τις εργασίες

---

## Phase 4 — dbt (Data Transformations)

### Τι είναι
Το **dbt** (data build tool) είναι ένα SQL-first transformation framework. Γράφεις transformations σε SQL files, και το dbt τα εκτελεί με version control, tests και documentation.

### Γιατί το χρησιμοποιούμε
- **SQL με version control**: κάθε transformation σε .sql αρχείο στο git
- **Tests**: αυτόματος έλεγχος data quality
- **Documentation**: auto-generated lineage graph
- **Refs**: αναφορές μεταξύ models χωρίς hardcoded names

### Δομή
```
dbt/
├── models/
│   ├── staging/          ← Views (δεν αποθηκεύουν data)
│   │   ├── stg_stock_prices.sql      ← από Silver layer
│   │   └── stg_daily_summary.sql     ← από daily_stock_summary
│   └── marts/            ← Tables (αποθηκεύουν data)
│       ├── fct_stock_performance.sql ← cumulative return, volatility
│       └── dim_symbol_stats.sql      ← aggregate stats ανά symbol
└── tests/
    ├── check_price_positive.sql
    ├── check_high_low.sql
    └── check_daily_return.sql
```

### Tests που τρέχουν
```yaml
not_null:     κανένα null στα critical fields
unique:       κάθε symbol μια φορά στο dim_symbol_stats
accepted_values: μόνο τα 6 γνωστά symbols
expression_is_true: close > 0, volume > 0
check_recency: δεδομένα όχι παλιότερα από 7 μέρες
equal_rowcount: πηγή και mart έχουν ίδιο count
```

### ODS vs DWH (αναλογία με Eurobank)
```
ODS (Operational Data Store) = staging layer
  → raw ή ελαφρώς καθαρισμένα από source systems
  → αντιστοιχεί σε: stock_prices, daily_stock_summary

DWH (Data Warehouse) = marts layer
  → καθαρό, transformations, για reporting
  → αντιστοιχεί σε: fct_stock_performance, dim_symbol_stats

Στην Eurobank/DB2: stored procedures + ETL jobs
Στο FinSight: dbt models με SQL files + version control
```

### Πώς να ελέγξεις
```bash
# dbt docs UI
http://localhost:8083

# Tests
docker exec finsight-dbt dbt test

# Results
docker exec finsight-postgres psql -U finsight -d finsight_db \
  -c "SELECT * FROM dim_symbol_stats;"
```

---

## Phase 5a — Sentiment Analysis

### Τι είναι
**Rule-based sentiment analysis** για financial news headlines. Ταχύτατο, χωρίς training, αξιόπιστο για financial text.

### Πώς δουλεύει
```python
POSITIVE_WORDS = {"surges", "beats", "record", "growth", ...}
NEGATIVE_WORDS = {"plunges", "loss", "layoffs", "downgrade", ...}

# Για κάθε headline:
pos_score = len(words ∩ POSITIVE_WORDS)
neg_score = len(words ∩ NEGATIVE_WORDS)

if pos_score > neg_score → POSITIVE
elif neg_score > pos_score → NEGATIVE
else → NEUTRAL
```

### Πηγές headlines
1. Yahoo Finance RSS feed (real headlines)
2. Synthetic headlines ανά symbol (fallback)

### Αποθήκευση
```sql
sentiment_scores (symbol, headline, sentiment, confidence, analyzed_at)
```

---

## Phase 5b — LSTM Price Prediction

### Τι είναι
**Long Short-Term Memory** neural network — τύπος RNN που "θυμάται" long-term patterns σε time series data.

### Γιατί LSTM για τιμές;
Οι τιμές μετοχών είναι **sequential** — η τιμή αύριο εξαρτάται από τις τιμές των τελευταίων Ν ημερών. Ένα απλό NN δεν θυμάται αυτή τη σχέση. Το LSTM έχει "memory cells" που κρατούν πληροφορίες για πολλά steps.

### Αρχιτεκτονική
```
Input: τελευταίες 20 κανονικοποιημένες τιμές
  ↓
LSTM Layer 1 (hidden_dim=64)
  ↓
LSTM Layer 2
  ↓
Dropout (0.2) — αποτρέπει overfitting
  ↓
Linear Layer
  ↓
Output: 1 τιμή (η επόμενη)
```

### Normalization
Οι τιμές κανονικοποιούνται στο [0,1] με MinMaxScaler γιατί:
- AAPL ~$300 vs NVDA ~$200 → διαφορετικές κλίμακες
- Το NN μαθαίνει καλύτερα με normalized data

### Αποθήκευση
```sql
price_predictions (symbol, current_price, predicted_price,
                   predicted_change, predicted_direction,
                   actual_price, direction_correct, evaluated_at)
```

### LSTM Accuracy Evaluation
Κάθε μέρα:
1. Κάνει νέα prediction
2. Συγκρίνει χθεσινή prediction με πραγματική τιμή
3. Υπολογίζει: price_error, direction_correct

---

## Phase 5b.5 — Neural Networks

### Sentiment Neural Network
**LSTM-based classifier** για financial sentiment.

```
Αρχιτεκτονική:
Text → Tokenization → Embedding(64) → LSTM(128) → Dropout → Linear → [NEG, NEU, POS]

Training data: 60 labeled financial headlines (20 ανά κλάση)
Epochs: 30
Αποθήκευση: /app/models/sentiment_nn.pt (φορτώνεται αν υπάρχει)
```

**Διαφορά από rule-based**:
- Rule-based: κοιτάει μόνο keywords
- NN: καταλαβαίνει context ("not good" ≠ "good")

### Price Direction Neural Network
**Feedforward NN** που προβλέπει UP/DOWN.

```
Features:
  - price_change, pct_change
  - ma5/price (normalized), ma20/price (normalized)
  - volume/1M
  - (ma5-ma20)/ma20

Αρχιτεκτονική:
[6 features] → Linear(64) → ReLU → Dropout → Linear(32) → ReLU → Linear(2)

Output: [P(DOWN), P(UP)]
```

**Class Imbalance**: λόγω του ότι ο producer τρέχει 24/7 αλλά το market είναι ανοιχτό μόνο 6.5h/day, ~75% των ticks δεν έχουν αλλαγή τιμής → model bias προς DOWN. Fix: class weights στο CrossEntropyLoss.

### Αποθήκευση
```sql
sentiment_nn_scores (symbol, headline, nn_sentiment, nn_confidence, ...)
price_direction_predictions (symbol, predicted_dir, confidence, prob_up, prob_down, ...)
```

---

## Phase 5c — LLM Summaries (Ollama)

### Τι είναι
Το **Ollama** τρέχει Large Language Models τοπικά — δωρεάν, χωρίς API key, χωρίς internet. Χρησιμοποιούμε **Llama 3.2 (3B parameters)**.

### Γιατί local LLM;
- **Privacy**: financial data δεν φεύγουν από τον υπολογιστή
- **Cost**: δωρεάν vs $0.01/1K tokens (OpenAI)
- **Production pattern**: τράπεζες και fintech χρησιμοποιούν local LLM

### Πώς δουλεύει
```
1. get_symbol_data(symbol)
   → μαζεύει: τιμή, MA5/MA20, sentiment, LSTM prediction, NN direction

2. build_prompt(data)
   → φτιάχνει structured prompt με όλα τα δεδομένα
   → "You are a financial analyst. Write 3 sentences about AAPL..."

3. call_ollama(prompt)
   → HTTP POST στο http://finsight-ollama:11434/api/generate
   → temperature=0.3 (factual, όχι creative)

4. get_rag_answer(symbol)  ← (ΝΕΟ, βλέπε Phase 7)
   → ξεχωριστό κανάλι: κάνει RAG retrieval πάνω σε μια σταθερή ερώτηση
     ("How is {symbol} performing overall?") και αποθηκεύει την απάντηση
     σε ξεχωριστή στήλη, ανεξάρτητα από το build_prompt() παραπάνω

5. save_reports(reports)
   → γράφει στο llm_reports table (report + rag_answer)
```

### Prompt Engineering
Καλές πρακτικές που χρησιμοποιούμε:
1. Ρόλος: "You are a concise financial analyst"
2. Συγκεκριμένα δεδομένα (όχι vague)
3. Explicit format: "Write exactly 3 sentences"
4. Constraints: "Max 100 words"

### Bugfix: NaN σε JSON
Το `data_snapshot` μπορεί να περιέχει `NaN` (π.χ. `daily_return` όταν δεν υπάρχει αρκετό ιστορικό). Η Python επιτρέπει `float('nan')`, αλλά το JSON spec όχι — το Postgres `jsonb` απορρίπτει το literal `NaN` token. Λύση: `_sanitize_for_json()` recursively αντικαθιστά `NaN`/`Infinity` με `None` πριν το `json.dumps()`.

### Αποθήκευση
```sql
llm_reports (symbol, report, model, data_snapshot JSONB, rag_answer TEXT, generated_at)
```

---

## Phase 6 — FastAPI REST API

### Τι είναι
Το **FastAPI** είναι ένα modern Python web framework για REST APIs. Είναι 2-3x πιο γρήγορο από Flask και έχει automatic documentation.

### Γιατί FastAPI;
- **Auto docs**: /docs → Swagger UI, /redoc → ReDoc
- **Type safety**: Pydantic models για validation
- **Async**: υποστηρίζει async/await
- **OpenAPI**: automatic schema generation

### Endpoints
```
GET  /                       → health check
GET  /symbols                → λίστα active symbols
POST /symbols                → προσθήκη νέου symbol
DELETE /symbols/{symbol}     → απενεργοποίηση symbol
GET  /prices/{symbol}        → τελευταίες τιμές + snapshot
GET  /sentiment/{symbol}     → rule-based + NN sentiment
GET  /predictions/{symbol}   → LSTM + NN + accuracy
GET  /report/{symbol}        → LLM report (incl. rag_answer)
GET  /dashboard               → όλα μαζί (για frontend)

POST /rag/query                → (ΝΕΟ) RAG Q&A σε όλα τα symbols
POST /rag/query/{symbol}       → (ΝΕΟ) RAG Q&A περιορισμένο σε ΕΝΑ symbol
POST /agent/query               → (ΝΕΟ) LangGraph agent, δυναμική επιλογή tool
```

### Πώς να ελέγξεις με Postman
```
GET  http://localhost:8088/
GET  http://localhost:8088/dashboard
GET  http://localhost:8088/prices/AAPL
GET  http://localhost:8088/report/AAPL

POST http://localhost:8088/rag/query
Body: {"question": "How is the overall market sentiment?"}

POST http://localhost:8088/rag/query/AAPL
Body: {"question": "How is AAPL performing overall?"}

POST http://localhost:8088/agent/query
Body: {"question": "Which symbols are being tracked?"}
```

### Swagger UI
```
http://localhost:8088/docs → interactive documentation
```

### Αρχιτεκτονική containers
```
Postman/Browser → finsight-api:8088 (FastAPI)
                        ↓ psycopg2                    ↓ requests
                 finsight-postgres:5432        finsight-ollama:11434
```

---

## Phase 7 — RAG (Retrieval-Augmented Generation)

### Τι είναι
Ένα LLM δεν ξέρει τα δικά μας δεδομένα (gold_symbol_snapshot, sentiment_scores, κτλ) — έχει μόνο ό,τι έμαθε στο training του. Το **RAG** λύνει αυτό με 2 βήματα: πρώτα **ανακτά** (retrieve) τα πιο σχετικά κομμάτια κειμένου από τη δική μας βάση (μέσω vector similarity search), και μετά τα βάζει μέσα στο prompt πριν ρωτήσει το LLM.

### Γιατί pgvector
- Ήδη υπάρχει Postgres (`finsight-postgres`) — απλά ενεργοποιείται ένα extension, όχι νέο container
- Ταιριάζει με DB2/Oracle/Postgres background — vector search μέσα στον ήδη γνωστό κόσμο των relational DBs

### Αρχιτεκτονική
```
FinSight raw data (gold_symbol_snapshot, sentiment_scores, sentiment_nn_scores,
                    price_predictions, price_direction_predictions,
                    fct_stock_performance, dim_symbol_stats)
        ↓ (Airflow task: rag_ingestion — τρέχει ΠΡΙΝ το llm_reports)
document_chunks (pgvector, HNSW index, cosine similarity)
        ↓ (POST /rag/query ή /rag/query/{symbol})
embed ερώτηση → cosine similarity search → top-k chunks → Llama 3.2 → answer
```

**Σημαντικό — καμία κυκλικότητα**: το `document_chunks` περιέχει **μόνο raw δεδομένα**, ΟΧΙ το `llm_reports`. Αν το LLM διάβαζε το δικό του προηγούμενο output σαν "πηγή αλήθειας", θα ήταν κυκλικό RAG. Αντίθετα, το `llm_reports.py` είναι αυτό που καταναλώνει το RAG (μέσω `get_rag_answer()`), όχι το αντίστροφο.

### Βασικές έννοιες
- **Embedding**: μετατροπή κειμένου σε vector 768 διαστάσεων (μοντέλο: `nomic-embed-text` μέσω Ollama). Κείμενα με παρόμοιο νόημα έχουν "κοντινά" vectors.
- **HNSW index**: αλγόριθμος approximate nearest-neighbor search — γρήγορη πλοήγηση σε γράφο αντί για γραμμική σύγκριση με όλα τα rows.
- **Cosine distance (`<=>`)**: το pgvector operator που μετράει ομοιότητα. Μικρότερη τιμή = πιο όμοιο. `1 - distance = similarity score`.
- **Replace-not-append**: το ingestion σβήνει τα παλιά chunks του ίδιου (symbol, source) πριν γράψει νέα, ώστε να μη συσσωρεύονται stale δεδομένα.

### Πίνακας
```sql
document_chunks (
    id, symbol, source_table, content, metadata JSONB,
    embedding vector(768), created_at
)
```

### Component: `ai/rag/rag_ingestion.py`
Τρέχει σαν Airflow task, μία φορά ανά DAG run. Για κάθε symbol × 4 raw πηγές (snapshot, sentiment, predictions, performance), φτιάχνει κείμενο, το κάνει embed, και το αποθηκεύει.

### Component: `ai/rag/retrieval_test.py`
Standalone δοκιμαστικό script για similarity search χωρίς LLM generation — χρήσιμο για να επιβεβαιώσεις ότι το retrieval δουλεύει σωστά πριν το συνδέσεις με οτιδήποτε άλλο.

### Endpoints (FastAPI)
```
POST /rag/query          → σε όλα τα symbols
POST /rag/query/{symbol} → φιλτραρισμένο σε ΕΝΑ symbol (WHERE symbol = %s στο SQL)
```

### Πώς να ελέγξεις
```bash
docker exec finsight-postgres psql -U finsight -d finsight_db \
  -c "SELECT symbol, source_table, created_at FROM document_chunks ORDER BY created_at DESC LIMIT 10;"
```

---

## Phase 8 — LangGraph Agent

### Τι είναι
Μέχρι το Phase 7, το `/rag/query` είναι μια **σταθερή αλυσίδα**: πάντα embed → πάντα retrieve → πάντα generate, ό,τι κι αν ρωτήσεις. Ένας **agent** είναι διαφορετικός: έχει στη διάθεσή του πολλά "εργαλεία" (tools) και **αποφασίζει μόνος του** ποιο/ποια να καλέσει, με τη σειρά που χρειάζεται, μέχρι να έχει αρκετά στοιχεία για να απαντήσει.

### Γιατί LangGraph
Μοντελοποιεί τον agent σαν **γράφημα καταστάσεων** (state graph) με **βρόχο** (cycle) — το LLM μπορεί να ξαναπεράσει από το ίδιο σημείο πολλές φορές, καλώντας διαφορετικά tools, μέχρι να αποφασίσει ότι έχει αρκετά στοιχεία. Αυτό το κάνει διαφορετικό από ένα απλό chain.

```
[ερώτηση] → [LLM: ποιο tool χρειάζομαι;]
                 ↓ (αν διάλεξε tool)
            [εκτέλεση tool] → πίσω στο LLM με το αποτέλεσμα
                 ↓ (αν αρκεί)
            [τελική απάντηση]
```

### Τα 3 tools
1. **`list_symbols()`** — λίστα ενεργών symbols (χρήσιμο σε γενικές ερωτήσεις)
2. **`get_snapshot(symbol)`** — τιμή, MA5/MA20, sentiment, predictions για ΕΝΑ symbol (γρήγορο SQL, χωρίς LLM)
3. **`rag_search(question, symbol=None)`** — το retrieval του Phase 7, προαιρετικά φιλτραρισμένο σε symbol

Κάθε tool ορίζεται με `@tool` decorator (LangChain), και το **docstring** της function είναι αυτό που διαβάζει το LLM για να αποφασίσει πότε να το χρησιμοποιήσει — γι' αυτό πρέπει να είναι σαφές, στα Αγγλικά.

### Πώς αποφασίζει (παράδειγμα από πραγματικό test)
```
"What is AAPL's current price and sentiment?" → get_snapshot("AAPL")
"How has NVDA performed historically?"          → rag_search("...", symbol="NVDA")
"Which symbols are being tracked?"               → list_symbols()
```
Το LLM διάλεξε σωστά και τα 3 tools, βασιζόμενο μόνο στα docstrings, χωρίς να του πούμε ρητά ποιο να χρησιμοποιήσει.

### Δύο components
- **`ai/agent/agent.py`** — standalone script για πρώτο testing (`docker run ... python agent.py "ερώτηση"`)
- **`api/agent_core.py`** — ίδια λογική ενσωματωμένη στο FastAPI. Ο agent χτίζεται **μία φορά** στην εκκίνηση του API (`_agent = build_agent()`), όχι σε κάθε request.

### Endpoint
```
POST /agent/query
Body: {"question": "..."}
```

### Γνωστό ρίσκο: parametric knowledge leakage
Σε ένα test, ο agent πρόσθεσε ονόματα εταιρειών ("Apple Inc.") που δεν υπήρχαν πουθενά στο tool output — τα "θυμήθηκε" από τη δική του pretraining γνώση, όχι από τα FinSight δεδομένα. Καλό παράδειγμα βασικού ρίσκου agents: μπλέκουν tool-data με δική τους "μνήμη" χωρίς ρητή διάκριση.

---

## Phase 9 — LoRA Fine-tuning

### Τι είναι το fine-tuning (πριν το LoRA)

Ένα LLM είναι, στην ουσία, δισεκατομμύρια αριθμοί ("weights"), οργανωμένοι σε layers. **Fine-tuning** σημαίνει: παίρνεις ένα ήδη εκπαιδευμένο μοντέλο και συνεχίζεις να το εκπαιδεύεις πάνω σε δικά σου δεδομένα, ώστε να μάθει νέα συμπεριφορά. **Πλήρες fine-tuning** αλλάζει *όλους* τους αριθμούς — για ένα μοντέλο δισεκατομμυρίων παραμέτρων, αυτό σημαίνει τεράστια μνήμη/υπολογιστική ισχύ (GPU), απαγορευτικό σε laptop χωρίς GPU.

### Τι είναι το LoRA (Low-Rank Adaptation)

Η ιδέα: αντί να αλλάξεις τους αρχικούς αριθμούς,
1. **Παγώνεις** εντελώς το αρχικό μοντέλο
2. Προσθέτεις μικρούς, νέους πίνακες ("adapters") δίπλα σε συγκεκριμένα layers (attention projections: `q_proj`, `v_proj`)
3. **Μόνο** αυτοί οι νέοι πίνακες εκπαιδεύονται — τυπικά 0.1%-1% του συνολικού μοντέλου

```
Χωρίς LoRA:  [3 δισ. αριθμοί] → όλοι αλλάζουν
Με LoRA:     [3 δισ. παγωμένοι αριθμοί] + [μερικά εκατ. νέοι, μικροί αριθμοί] ← μόνο αυτοί εκπαιδεύονται
```

### Γιατί μικρό μοντέλο (Qwen2.5-0.5B) αντί για Llama 3.2 (3B)

Το LoRA μειώνει *πόσοι αριθμοί εκπαιδεύονται*, όχι *πόσοι αριθμοί συμμετέχουν στο forward pass*. Σε CPU, ένα 3B μοντέλο είναι πολύ αργό ακόμα και με LoRA. Χρησιμοποιήσαμε **Qwen2.5-0.5B-Instruct** (Apache 2.0, ~0.5 δισ. παράμετροι) — ίδια ακριβώς λογική, αλλά training σε ~10-18 λεπτά αντί για ώρες.

### Πώς δουλεύει το training — βήμα-βήμα (νευρωνικό δίκτυο, Transformer)

1. **Forward pass**: δίνουμε ένα training example (`"Classify this financial headline: ..."` → `{"sentiment": "POSITIVE", ...}`). Το μοντέλο προβλέπει, token-by-token, το επόμενο token. Πριν το training, οι προβλέψεις είναι τυχαίες.
2. **Loss**: συγκρίνουμε την πρόβλεψη με το πραγματικό σωστό token (labels) — ίδια λογική με το `CrossEntropyLoss` του NN sentiment classifier.
3. **Backward pass (backpropagation)**: υπολογίζονται τα **gradients** — "αν άλλαζα λίγο κάθε αριθμό, θα μειωνόταν το loss;" (chain rule, ίδια μαθηματική διαδικασία με το LSTM training).
4. **Ενημέρωση weights**: ο optimizer (AdamW) ενημερώνει τους αριθμούς προς τη σωστή κατεύθυνση, βάσει `learning_rate` (`2e-4`).

**Η διαφορά με κανονικό NN training**: στο LSTM σου, το Βήμα 4 ενημερώνει *όλους* τους αριθμούς. Με LoRA, τα Βήματα 3-4 υπολογίζονται *μόνο* για τους μικρούς adapter-πίνακες (0.1093% στο δικό μας run) — όλοι οι υπόλοιποι αριθμοί του Qwen2.5 συμμετέχουν στο forward pass αλλά ποτέ δεν ενημερώνονται.

**Epochs/steps**: 55 training examples ÷ (batch_size=2 × gradient_accumulation=4) ≈ 7 steps/epoch × 3 epochs = 21 total steps. Ένα epoch = το μοντέλο είδε όλα τα training examples μία φορά.

### Training data: από πού προήλθαν τα 55 παραδείγματα

```
40 από sentiment_examples (τα curated παραδείγματα του Phase 5a/RAG few-shot)
15 από llm_sentiment_analysis (ΠΡΑΓΜΑΤΙΚΑ headlines — AAPL/AMZN/GOOGL/MSFT/NVDA
   — που είχε ήδη αναλύσει σωστά το llm_sentiment.py, με τη βοήθεια του
   few-shot RAG). Η ιδέα: "αποστάζουμε" τη γνώση που παλιότερα χρειαζόταν
   retrieval + few-shot context, ώστε να ζει πλέον μέσα στα weights.
```

### Αρχεία: `ai/lora/`
```
export_training_data.py   → μαζεύει τα 55 παραδείγματα από τη βάση σε JSONL
train_lora.py              → LoRA training (LoraConfig r=8, alpha=16, q_proj/v_proj)
compare_before_after.py    → σύγκριση με το ΙΔΙΟ (ρητό, JSON-schema) prompt του training
compare_vague_prompt.py    → σύγκριση με ΑΣΑΦΕΣ prompt (diagnostic only, όχι production)
lora_sentiment.py           → batch inference (Airflow task), χωρίς Ollama/RAG
```

### Bugfix που χρειάστηκε: padding/labels mismatch

Το πρώτο training attempt έσκασε: `ValueError: expected sequence of length 84 at dim 1 (got 82)`. Αιτία: το custom `labels` field είχε μεταβλητό μήκος ανά παράδειγμα (διαφορετικό μήκος prompt ανά headline) χωρίς σταθερό padding — ο collator δεν μπορούσε να τα "στοιβάξει" σε batch. Λύση: `padding="max_length"` σε κάθε tokenization, και μασκάρισμα (label=-100) τόσο του prompt όσο και των padding tokens, ώστε το loss να υπολογίζεται μόνο πάνω στο πραγματικό completion.

### Πρώτο πείραμα: `compare_before_after.py` (ρητό JSON-schema prompt)

Και τα δύο μοντέλα (πριν/μετά) απάντησαν **σωστά** σε όλα τα 5 test headlines, σε έγκυρο JSON. Η μόνη διαφορά: `"Hold"` → `"HOLD"` (μικρή στιλιστική συνέπεια). **Ερμηνεία**: το Qwen2.5-0.5B-*Instruct* είναι ήδη αρκετά ικανό να ακολουθήσει μια εξαιρετικά ρητή, ξεκάθαρη οδηγία χωρίς fine-tuning — τα 5 test headlines ήταν επίσης σχετικά "εύκολα" (ξεκάθαρα θετικά/αρνητικά). Μικρό περιθώριο να φανεί η αξία του LoRA εδώ.

### Δεύτερο πείραμα: `compare_vague_prompt.py` (ασαφές prompt, χωρίς JSON schema)

Και τα δύο μοντέλα απάντησαν με ελεύθερο, αναλυτικό κείμενο (όχι JSON) — ο adapter **δεν γενικεύτηκε** σε νέο prompt format. Μικρή διαφορά μόνο σε ένα headline (πιο σύντομη απάντηση).

**Το πραγματικό συμπέρασμα**: το LoRA **δεν έμαθε γενική ικανότητα "sentiment analysis"** — έμαθε ένα στενό, συγκεκριμένο mapping: *"σε ΑΥΤΟ το prompt format, απάντα με ΑΥΤΟ το JSON schema"*. Αυτό είναι αναμενόμενο με μόλις 55 παραδείγματα, όλα με τον ίδιο σταθερό prompt — θα χρειαζόταν πολύ περισσότερα, πιο ποικίλα training data (διαφορετικά prompts/formats) για πραγματική γενίκευση. Η αξία που πήραμε: αξιόπιστο, δομημένο output για το **συγκεκριμένο** production workflow (`lora_sentiment.py`), χωρίς πια να χρειάζεται RAG retrieval ή Ollama round-trip.

### Integration: γιατί DAG task και όχι Ollama/FastAPI

Ο LoRA adapter είναι σε **HuggingFace/PEFT format** — το Ollama τρέχει μοντέλα σε **GGUF format** (llama.cpp). Για να μπει στο Ollama θα χρειαζόταν merge του adapter στο base model + μετατροπή σε GGUF (μη τετριμμένο, δεν το κάναμε). Οι δύο ρεαλιστικές επιλογές ήταν:
- **DAG task** (αυτό διαλέξαμε) — ταιριάζει φυσικά με batch/offline use case, δεν βαραίνει το ελαφρύ `finsight-api` container
- FastAPI endpoint — θα πρόσθετε `torch`+`transformers`+`peft` (βαριές dependencies) στο API image, μόνιμη κατανάλωση μνήμης

### Deployment trick: "ψήσιμο" του adapter μέσα στο image

Ο adapter αποθηκεύεται αρχικά **μέσα** στο εφήμερο `docker run --rm` container — χάνεται μόλις το container κλείσει, εκτός αν γίνει volume mount (`-v .../lora_adapter:/app/lora_adapter`) κατά το training. Για το DAG task, αντί να χρειάζεται volume mount σε κάθε run, ο ήδη-εκπαιδευμένος adapter **αντιγράφεται μέσα στο Docker image** (`COPY lora_adapter ./lora_adapter` στο Dockerfile) — έτσι ταξιδεύει μαζί με τον κώδικα, χωρίς host-path περιπλοκές μέσα από το Airflow container. **Σημαντικό**: μετά από κάθε νέο training, χρειάζεται `docker build` ξανά ώστε ο νέος adapter να μπει στο image.

### Πίνακας
```sql
lora_sentiment_analysis (symbol, headline, sentiment, recommendation, model, analyzed_at)
```

---

## Phase 10 — Multi-Indicator Technical Signals (RSI, MACD, Bollinger Bands)

### Το πρόβλημα με το μόνο MA5/MA20 crossover

Ένα και μοναδικό signal (MA5 > MA20 → BULLISH) δίνει πολλά false positives. Λύση: **περισσότεροι, ανεξάρτητοι δείκτες που "ψηφίζουν" μαζί**, ώστε να χρειάζεται συμφωνία (>= 2 από 4) πριν βγει τελικό BUY/SELL.

### Οι 3 νέοι δείκτες

- **RSI (14 ticks)**: RSI<30 → oversold (BUY), RSI>70 → overbought (SELL)
- **MACD (12/26/9)**: momentum — θετικό histogram → επιταχύνουσα ανοδική τάση
- **Bollinger Bands (20 ticks, ±2σ)**: τιμή κάτω από κάτω band → στατιστικά "φθηνή"

### Τεχνικό πρόβλημα: EMA είναι αναδρομικό

Το RSI/MACD βασίζονται σε **Exponential Moving Average** — κάθε τιμή εξαρτάται από την προηγούμενη. Τα Spark `Window` functions δεν κάνουν αναδρομικούς υπολογισμούς. Λύση: **`groupBy("symbol").applyInPandas()`** — δεδομένα ανά symbol → pandas function με `.ewm()` → πίσω σε Spark DataFrame.

### Composite Score (voting system)

```
ma_vote + rsi_vote + macd_vote + bb_vote = composite_score
composite_score >= 2  → BUY
composite_score <= -2 → SELL
αλλιώς                 → HOLD
```

### Πού ενημερώθηκε

`spark_jobs/bronze_to_silver.py` (RSI/MACD/Bollinger) · `spark_jobs/silver_to_gold.py` (composite_score/recommendation) · `dbt/models/staging/stg_stock_prices.sql` + `schema.yml` (νέες στήλες/tests) · `api/main.py` (`/prices`, `/dashboard`) · `ai/rag/rag_ingestion.py` (πλουσιότερο context) · `ai/llm/llm_reports.py` (καλύτερο prompt) · `ai/neural_networks/train_price_direction.py` (6→8 features, χρειάστηκε πλήρες retrain λόγω ασύμβατου schema).

### Bugs που χρειάστηκαν διόρθωση

1. **`ModuleNotFoundError: No module named 'pandas'`** στο Spark container → `pip install pandas pyarrow` σε master **και** worker
2. **Schema mismatch σε `truncate=true` overwrite**: νέες στήλες σε ήδη υπάρχοντα πίνακα-στόχο δεν περνάνε με `truncate` mode. Λύση: `DROP TABLE ... CASCADE` (χρειάστηκε CASCADE γιατί το dbt view `stg_stock_prices` εξαρτιόταν από τον πίνακα) πριν το ξανά-write.

---

## Phase 11 — Kubernetes (Minikube)

### Γιατί μόνο το FastAPI

Το K8s ταιριάζει σε **stateless, μόνιμα-ζωντανά** services. Δεν ταιριάζει σε stateful (Postgres/Kafka — StatefulSets/PVC, πολύ πιο σύνθετο) ούτε σε one-off batch scripts (sentiment/LSTM/LLM/RAG/agent/LoRA — τρέχουν και τερματίζουν).

### Εγκατάσταση με Scoop (όχι χειροκίνητο download)

```powershell
scoop install minikube
```
Το Scoop διαχειρίζεται αυτόματα PATH μέσω "shims" — καμία χειροκίνητη ρύθμιση.

### Εκκίνηση cluster

```powershell
minikube start --driver=docker --cpus=4 --memory=6g
kubectl get nodes
```

### Build image ΜΕΣΑ στο Minikube's Docker daemon

```powershell
& minikube docker-env --shell powershell | Invoke-Expression
docker build -t finsight-api:local ./api
minikube image ls | Select-String finsight
```
Το Minikube έχει δικό του, ξεχωριστό Docker daemon — χωρίς το `docker-env` switch, το image θα χτιζόταν στο λάθος daemon.

### Deploy

```powershell
kubectl apply -f .
kubectl get pods -n finsight
```

### Πρακτικά tests

```powershell
# Self-healing
kubectl delete pod <pod-name> -n finsight
kubectl get pods -n finsight -w   # νέο pod αυτόματα

# Scaling
kubectl scale deployment finsight-api -n finsight --replicas=4

# Πρόσβαση (Windows+Docker driver χρειάζεται tunnel, ζωντανό μόνο όσο μένει ανοιχτό το terminal)
minikube service finsight-api -n finsight --url

# Dashboard (default namespace στο UI, χρειάζεται manual αλλαγή σε "finsight")
minikube dashboard
```

---

## Phase 12 — Databricks (Community/Free Edition)

### Γιατί δεύτερο, ανεξάρτητο pipeline

Δεν έχει πρόσβαση στο τοπικό Docker network (Kafka/Postgres), και δεν έχει νόημα να "διπλασιάσουμε" τα ήδη λειτουργικά AI components. Το νέο pipeline είναι αυτόνομο (yfinance μέσα σε notebook), ίδια Medallion λογική, με έμφαση σε Databricks-specific εργαλεία.

### Notebooks

```
01_bronze_ingestion   → yfinance (period="3mo") → Delta table (append)
02_silver_transform   → cleaning + MA5/MA20 + RSI/MACD/Bollinger
03_gold_snapshot      → τελευταίο snapshot + composite BUY/SELL/HOLD
04_mlflow_model       → RandomForestClassifier + MLflow tracking
05_dlt_pipeline       → Silver+Gold σε Delta Live Tables (DLT) declarative μορφή
```

### Βασικές έννοιες

- **Delta table**: ACID transactions, time travel, schema enforcement πάνω από Parquet
- **`overwriteSchema=true`**: ρητά απαιτούμενο όταν αλλάζει schema σε `overwrite` (ίδιο πρόβλημα με JDBC schema mismatch, διαφορετική λύση)
- **`%sql` / `%pip`**: cell magics για εναλλαγή γλώσσας/εγκατάσταση packages μέσα στο notebook
- **Serverless cluster**: αυτόματη διαχείριση compute

### Job vs Pipeline (DLT) — η βασική διαφορά

| Σενάριο | Εργαλείο |
|---|---|
| Καθαρό ETL, αυτόματο dependency resolution + built-in data quality | **Pipeline (DLT)** |
| ML training, dbt, custom scripts | **Job** |
| Streaming/incremental data | **Pipeline (DLT)** |
| Πλήρης έλεγχος πάνω στη λογική κάθε βήματος | **Job** |

**Job**: χειροκίνητο "Depends on" wiring ανά task.
```
bronze_ingestion → silver_transform ──┬──→ gold_snapshot
                                        └──→ mlflow_training   (παράλληλα, όχι μετά)
```

**Pipeline (DLT)**: δηλωτικό, αυτόματο dependency resolution από τα `dlt.read()` references:
```python
@dlt.table(name="silver_stock_prices_dlt")
@dlt.expect_or_drop("valid_price", "close > 0")
@dlt.expect("valid_rsi", "rsi14 BETWEEN 0 AND 100")
def silver_stock_prices_dlt(): ...

@dlt.table(name="gold_symbol_snapshot_dlt")
def gold_symbol_snapshot_dlt():
    silver = dlt.read("silver_stock_prices_dlt")   # ← αυτόματη σειρά εκτέλεσης
```
Το `01_bronze_ingestion` παραμένει Job task (εξωτερικό API call με side effects — ασύμβατο με τη δηλωτική φύση DLT).

### MLflow — experiment tracking

```python
mlflow.set_experiment("/Users/<email>/finsight_price_direction")
with mlflow.start_run(run_name="random_forest_v1"):
    model = RandomForestClassifier(n_estimators=100, max_depth=5)
    model.fit(X_train, y_train)
    mlflow.log_param("n_estimators", 100)
    mlflow.log_metric("accuracy", acc)
    mlflow.sklearn.log_model(model, "model")
```
Κάθε `start_run()` = νέο, μοναδικό run. Αν δεν εμφανίζεται αυτόματα στο sidebar "Experiments" tab: **Workspace → Users → <email> → <experiment name>**. Πρώτο αποτέλεσμα: accuracy 0.528 (οριακά > τυχαίο) — αναμενόμενο, ο στόχος ήταν το workflow, όχι η ακρίβεια.

### SQL Alert

```sql
SELECT COUNT(*) AS sell_count
FROM finsight.gold_symbol_snapshot_dlt
WHERE recommendation = 'SELL'
```
Condition: `sell_count > 0` → email notification. Χρησιμοποιούμε `COUNT(*)` γιατί τα Databricks Alerts συγκρίνουν μία μοναδική τιμή, όχι λίστα.

---


stock_prices              ← Bronze: raw ticks από Kafka
stock_prices_silver       ← Silver: cleaned + MA5/MA20
gold_daily_metrics        ← Gold: daily OHLCV aggregation
gold_symbol_snapshot      ← Gold: latest price + signals

-- Daily batch
daily_stock_summary       ← daily OHLCV από Airflow

-- dbt models
stg_stock_prices          ← VIEW: staging
stg_daily_summary         ← VIEW: staging
fct_stock_performance     ← TABLE: cumulative return, volatility, rank
dim_symbol_stats          ← TABLE: aggregate stats ανά symbol

-- AI/ML
sentiment_scores          ← rule-based sentiment
sentiment_nn_scores       ← Neural Network sentiment
price_predictions         ← LSTM predictions + evaluation
price_direction_predictions ← NN direction predictions
llm_reports               ← LLM-generated reports + rag_answer column

-- RAG
document_chunks           ← pgvector embeddings (raw data only, no llm_reports)
sentiment_examples        ← 40 curated few-shot phrases (pgvector), "skills material" για sentiment RAG
llm_sentiment_analysis    ← LLM sentiment + BUY/SELL/HOLD recommendation, RAG-assisted, με matched_examples (explainability)
lora_sentiment_analysis   ← ίδιο σκοπό, από το LoRA fine-tuned μοντέλο (χωρίς RAG/Ollama)

-- Config
watched_symbols           ← active symbols (source of truth)
```

---

## Docker Services — Πλήρης Λίστα

| Container | Port | Τι κάνει |
|---|---|---|
| finsight-zookeeper | - | Συντονίζει Kafka |
| finsight-kafka | 9092 | Message broker |
| finsight-kafka-ui | 8080 | Kafka web UI |
| finsight-postgres | 5433→5432 | Κύρια βάση δεδομένων + pgvector |
| finsight-producer | - | Στέλνει τιμές στο Kafka |
| finsight-consumer | - | Γράφει Kafka→PostgreSQL |
| finsight-airflow-db | - | Airflow metadata DB |
| finsight-airflow-init | - | Αρχικοποίηση (εφάπαξ) |
| finsight-airflow-webserver | 8081 | Airflow UI |
| finsight-airflow-scheduler | - | Εκτελεί DAGs |
| finsight-spark-master | 8082 | Spark master |
| finsight-spark-worker | - | Spark worker |
| finsight-dbt | 8083 | dbt docs server |
| finsight-ollama | 11434 | Local LLM server |
| finsight-sentiment | - | Sentiment analysis |
| finsight-lstm | - | LSTM predictions |
| finsight-neural-networks | - | NN sentiment + direction |
| finsight-llm | - | LLM reports + RAG answer |
| finsight-api | 8088 | FastAPI REST API (incl. RAG + agent) |

**Σημείωση**: `finsight-ai-rag` και `finsight-ai-agent` (standalone script) **δεν** είναι μόνιμα running services στο `docker-compose.yml` — τρέχουν σαν one-off `docker run --rm` (το `rag_ingestion` μέσα από Airflow task, το `agent.py` χειροκίνητα για testing), ίδιο pattern με τα `finsight-sentiment`/`finsight-lstm`/`finsight-llm`.

---

## Εκκίνηση Project

### Πρώτη φορά
```bash
# Mac/Linux
./setup-env.sh        # δημιουργεί .env με password
docker compose up -d  # εκκινεί όλα τα services
./setup.sh            # first-time setup

# Windows
.\setup-env.ps1
docker compose up -d
.\setup.ps1
```

### Κανονική εκκίνηση (μετά από restart)
```bash
docker compose up -d
# Περίμενε 2 λεπτά
# Άνοιξε http://localhost:8081 → Trigger DAG αν θέλεις manual run
```

### Χρήσιμες εντολές
```bash
# Logs
docker logs --tail 20 finsight-producer
docker logs --tail 20 finsight-consumer

# Fix yfinance (αν σπάσει)
docker exec finsight-producer pip install --upgrade yfinance
docker restart finsight-producer

# Manual Spark jobs
docker exec finsight-spark-master /opt/spark/bin/spark-submit \
  --master spark://spark-master:7077 \
  --packages org.postgresql:postgresql:42.7.3 \
  /opt/spark_jobs/bronze_to_silver.py

# dbt
docker exec finsight-dbt dbt run
docker exec finsight-dbt dbt test

# RAG ingestion (manual test)
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-rag python rag_ingestion.py

# LangGraph agent (manual test)
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-agent python agent.py "How is AAPL performing?"

# Data quality check
docker exec finsight-postgres psql -U finsight -d finsight_db \
  -c "SELECT count(*) FROM stock_prices;"
```

---

## Τεχνολογίες & Γιατί

| Τεχνολογία | Γιατί |
|---|---|
| **Apache Kafka** | Real-time streaming, decoupling producer/consumer |
| **Apache Spark** | Distributed processing, Medallion Architecture |
| **Apache Airflow** | Orchestration, scheduling, monitoring |
| **dbt** | SQL transformations με version control + tests |
| **PostgreSQL + pgvector** | Αξιόπιστη relational DB + vector search χωρίς νέο DB engine |
| **PyTorch** | Neural networks (LSTM, sentiment NN) |
| **Ollama/Llama 3.2** | Local LLM, privacy, free — generation + embeddings (nomic-embed-text) |
| **LangGraph / LangChain** | Tool-using agent με δυναμική επιλογή ενεργειών |
| **FastAPI** | Modern REST API, auto-docs, type-safe |
| **Docker Compose** | Container orchestration σε single machine |
| **yfinance** | Yahoo Finance API (unofficial, free) |
| **scikit-learn** | Data preprocessing (MinMaxScaler, StandardScaler) |

---

## Patterns & Concepts

### Lambda Architecture
```
Speed Layer:  Kafka streaming → real-time ticks
Batch Layer:  Airflow DAG → daily processing
Serving Layer: FastAPI → unified access
```

### Medallion Architecture (Databricks pattern)
```
Bronze: raw data, never modified
Silver: cleaned + enriched
Gold:   business-ready aggregations
```

### Event Time vs Processing Time
```
event_time:   πότε συνέβη το γεγονός (Wall Street)
ingested_at:  πότε καταγράφηκε στη βάση μας
```

### Class Imbalance (ML)
Όταν μια κλάση εμφανίζεται πολύ πιο συχνά → model bias.
Fix: class weights στο loss function.

### ODS vs DWH
```
ODS: Operational Data Store → σχεδόν raw, για operations
DWH: Data Warehouse → καθαρό, για analytics/reporting
```

### RAG vs Fine-tuning
```
RAG: το LLM παραμένει αναλλοίωτο, τα δεδομένα ενημερώνονται στο retrieval layer
     → φθηνό, άμεσο, εύκολο να ενημερωθεί (νέο ingestion run)
Fine-tuning: αλλάζεις τα weights του ίδιου του μοντέλου
     → ακριβό, αργό, αλλά το μοντέλο "μαθαίνει" πιο βαθιά patterns
```

### Chain vs Agent
```
Chain (π.χ. /rag/query): σταθερή, προκαθορισμένη σειρά βημάτων
Agent (π.χ. /agent/query): το LLM αποφασίζει δυναμικά ποιο tool/βήμα επόμενο
```

---

## Παράρτημα: Command Cheat Sheet (PowerShell + psql)

Όλες οι εντολές build/run/έλεγχος για κάθε νέο component, οργανωμένες μαζί για γρήγορη αναφορά.

### RAG (`ai/rag/`)

```powershell
# Build
docker build -t finsight-ai-rag ./ai/rag

# Ingestion (γεμίζει το document_chunks — raw sources μόνο)
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-rag python rag_ingestion.py

# Retrieval test (χωρίς LLM generation, μόνο similarity search)
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-rag python retrieval_test.py "How is AAPL performing?"
```
```sql
-- Έλεγχος chunks
SELECT symbol, source_table, created_at FROM document_chunks ORDER BY created_at DESC LIMIT 10;

-- Καθαρισμός stale source (π.χ. αν αφαιρέθηκε source από το SOURCE_BUILDERS)
DELETE FROM document_chunks WHERE source_table = 'llm_reports';
```

### LangGraph Agent (`ai/agent/`)

```powershell
docker build -t finsight-ai-agent ./ai/agent

# Standalone test με ερώτηση
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-agent python agent.py "Which symbols are being tracked?"
```

### LLM Sentiment + Recommendation (`ai/llm_sentiment/`)

```powershell
docker build -t finsight-ai-llm-sentiment ./ai/llm_sentiment

# Seeding (ΜΙΑ ΦΟΡΑ — γεμίζει το sentiment_examples)
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-llm-sentiment python seed_examples.py

# Batch analysis
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-llm-sentiment python llm_sentiment.py
```
```sql
-- Έλεγχος curated παραδειγμάτων
SELECT phrase, label, category FROM sentiment_examples ORDER BY category;

-- Έλεγχος αναλύσεων, με explainability (ποια παραδείγματα χρησιμοποιήθηκαν)
SELECT symbol, headline, sentiment, confidence, recommendation, reasoning, matched_examples
FROM llm_sentiment_analysis ORDER BY analyzed_at DESC LIMIT 10;
```

### LoRA Fine-tuning (`ai/lora/`)

```powershell
# Build (χρειάζεται τον ήδη-εκπαιδευμένο adapter τοπικά ΠΡΙΝ το πρώτο "production" build)
docker build -t finsight-ai-lora ./ai/lora

# Export training data + training (ΜΕ volume mount ώστε ο adapter να ΜΗΝ χαθεί
# όταν κλείσει το --rm container)
docker run --rm --network finsight-ai_default --env-file .env `
  -v ${PWD}/ai/lora/lora_adapter:/app/lora_adapter `
  finsight-ai-lora sh -c "python export_training_data.py && python train_lora.py"

# Σύγκριση πριν/μετά, ρητό JSON-schema prompt (ίδιο με το training)
docker run --rm --network finsight-ai_default --env-file .env `
  -v ${PWD}/ai/lora/lora_adapter:/app/lora_adapter `
  finsight-ai-lora python compare_before_after.py

# Σύγκριση πριν/μετά, ασαφές prompt (diagnostic — βλέπε τι πραγματικά "έμαθε")
docker run --rm --network finsight-ai_default --env-file .env `
  -v ${PWD}/ai/lora/lora_adapter:/app/lora_adapter `
  finsight-ai-lora python compare_vague_prompt.py

# Μετά το training: rebuild ΩΣΤΕ ο adapter να "ψηθεί" μέσα στο image
# (χρειάζεται COPY lora_adapter ./lora_adapter στο Dockerfile)
docker build -t finsight-ai-lora ./ai/lora

# Production batch inference (ΧΩΡΙΣ volume mount — ο adapter είναι ήδη μέσα στο image)
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-lora python lora_sentiment.py
```
```sql
SELECT symbol, sentiment, recommendation, model, analyzed_at
FROM lora_sentiment_analysis ORDER BY analyzed_at DESC LIMIT 10;
```

### Γενικά, χρήσιμα σε όλα τα components

```powershell
# Δες logs ενός τρέχοντος container
docker logs --tail 50 finsight-api

# Μπες μέσα σε container για debugging
docker exec -it finsight-postgres bash

# Καθαρισμός docker build cache (αν κάτι "κολλάει" σε παλιό layer)
docker build --no-cache -t <image-name> <path>

# Restart ενός service μετά από αλλαγή στο docker-compose.yml
docker compose up -d <service-name>
```
```sql
-- Γρήγορος έλεγχος schema ενός πίνακα
\d table_name

-- Λίστα όλων των extensions (επιβεβαίωση ότι το pgvector είναι ενεργό)
\dx
```

### Multi-indicator Spark/dbt (Phase 10)

```powershell
# Επανάληψη πλήρους Bronze→Silver→Gold μετά από schema change (νέες στήλες)
docker exec finsight-postgres psql -U finsight -d finsight_db -c "DROP TABLE stock_prices_silver CASCADE;"

docker exec finsight-spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages org.postgresql:postgresql:42.7.3 /opt/spark_jobs/bronze_to_silver.py
docker exec finsight-spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages org.postgresql:postgresql:42.7.3 /opt/spark_jobs/silver_to_gold.py

# pandas/pyarrow (χρειάζεται για applyInPandas — RSI/MACD)
docker exec -u root finsight-spark-master pip install pandas pyarrow
docker exec -u root finsight-spark-worker pip install pandas pyarrow

docker exec finsight-dbt dbt run
docker exec finsight-dbt dbt test

# NN retrain μετά από feature change (ασύμβατο παλιό μοντέλο)
docker run --rm -v finsight-ai_nn_models:/app/models busybox rm -f /app/models/price_direction_nn.pt /app/models/price_direction_scaler.json
docker run --rm -v finsight-ai_nn_models:/app/models busybox ls -la /app/models
docker build --no-cache -t finsight-ai-neural-networks ./ai/neural_networks
docker run --rm --network finsight-ai_default --env-file .env finsight-ai-neural-networks python train_price_direction.py
```
```sql
SELECT symbol, price, rsi14, macd_hist FROM stock_prices_silver ORDER BY event_time DESC LIMIT 5;
SELECT symbol, price, ma5_signal, composite_score, recommendation FROM gold_symbol_snapshot;
```

### Kubernetes / Minikube (Phase 11)

```powershell
scoop install minikube
minikube start --driver=docker --cpus=4 --memory=6g
kubectl get nodes

& minikube docker-env --shell powershell | Invoke-Expression
docker build -t finsight-api:local ./api
minikube image ls | Select-String finsight

kubectl apply -f .
kubectl get pods -n finsight
kubectl get pods -n finsight -w

kubectl delete pod <pod-name> -n finsight          # test self-healing
kubectl scale deployment finsight-api -n finsight --replicas=4
minikube service finsight-api -n finsight --url
minikube dashboard
```

---

*Επόμενα βήματα (roadmap): AWS Bedrock/LLMOps, Power BI dashboard πάνω στο FinSight.*
