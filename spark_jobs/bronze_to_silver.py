"""
Spark Job: Bronze → Silver

Διαβάζει raw stock_prices από PostgreSQL (Bronze),
κάνει cleaning + enrichment, και γράφει Silver layer.

Τι κάνει:
- Αφαιρεί duplicates
- Φιλτράρει invalid τιμές
- Προσθέτει moving averages (MA5, MA20)
- Προσθέτει price_change και pct_change
- (ΝΕΟ) Προσθέτει RSI, MACD, Bollinger Bands — υπολογισμένα πάνω στα
  τελευταία Ν ticks ανά symbol (ίδια λογική με το ήδη υπάρχον MA5/MA20,
  όχι ημερήσια δεδομένα όπως θα ήταν σε ένα daily-close dataset)
- Γράφει στον πίνακα stock_prices_silver
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, DoubleType
import pandas as pd

# ── Spark Session ──────────────────────────────────────────────────────────
spark = SparkSession.builder \
    .appName("FinSight Bronze to Silver") \
    .master("spark://spark-master:7077") \
    .config("spark.jars.packages", "org.postgresql:postgresql:42.7.3") \
    .config("spark.executor.memory", "512m") \
    .config("spark.driver.memory", "512m") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

# ── PostgreSQL connection ──────────────────────────────────────────────────
PG_URL = "jdbc:postgresql://finsight-postgres:5432/finsight_db"
PG_PROPS = {
    "user":     "finsight",
    "password": "finsight123",
    "driver":   "org.postgresql.Driver",
}

print("=" * 50)
print("  Bronze → Silver transformation")
print("=" * 50)

# ── Step 1: Διάβασε Bronze ─────────────────────────────────────────────────
print("\n[1/6] Διαβάζω Bronze layer...")
bronze_df = spark.read.jdbc(url=PG_URL, table="stock_prices", properties=PG_PROPS)
total_bronze = bronze_df.count()
print(f"      {total_bronze} rows στο Bronze")

# ── Step 2: Cleaning ───────────────────────────────────────────────────────
print("\n[2/6] Cleaning...")

silver_df = bronze_df \
    .filter(F.col("price") > 0) \
    .filter(F.col("volume") > 0) \
    .filter(F.col("price").isNotNull()) \
    .dropDuplicates(["symbol", "event_time"])

print(f"      {silver_df.count()} rows μετά το cleaning "
      f"(αφαιρέθηκαν {total_bronze - silver_df.count()})")

# ── Step 3: Moving Averages ────────────────────────────────────────────────
print("\n[3/6] Υπολογίζω moving averages...")

window_5  = Window.partitionBy("symbol").orderBy("event_time").rowsBetween(-4, 0)
window_20 = Window.partitionBy("symbol").orderBy("event_time").rowsBetween(-19, 0)
window_lag = Window.partitionBy("symbol").orderBy("event_time")

silver_df = silver_df \
    .withColumn("ma5",  F.round(F.avg("price").over(window_5),  4)) \
    .withColumn("ma20", F.round(F.avg("price").over(window_20), 4)) \
    .withColumn("prev_price", F.lag("price", 1).over(window_lag)) \
    .withColumn("price_change", F.round(F.col("price") - F.col("prev_price"), 4)) \
    .withColumn("pct_change",
        F.round((F.col("price") - F.col("prev_price")) / F.col("prev_price") * 100, 4)
    ) \
    .drop("prev_price")

# ── Step 4: RSI / MACD / Bollinger Bands (ΝΕΟ) ─────────────────────────────
# Το RSI και το MACD βασίζονται σε Exponential Moving Average (EMA) — κάθε
# τιμή εξαρτάται αναδρομικά από την προηγούμενη EMA τιμή. Τα native Spark
# window functions δεν υποστηρίζουν αναδρομικούς υπολογισμούς, γι' αυτό
# χρησιμοποιούμε applyInPandas: παίρνουμε τα δεδομένα ΑΝΑ SYMBOL (ώστε το
# RSI της AAPL να μην "βλέπει" τιμές της TSLA), τα δίνουμε σε μια κανονική
# pandas function που έχει έτοιμο .ewm() ακριβώς γι' αυτή τη δουλειά, και τα
# ξαναγυρίζουμε σε Spark DataFrame.
print("\n[4/6] Υπολογίζω RSI, MACD, Bollinger Bands...")

def compute_indicators(pdf: pd.DataFrame) -> pd.DataFrame:
    pdf = pdf.sort_values("event_time").reset_index(drop=True)

    # RSI (14 ticks)
    delta = pdf["price"].diff()
    gain = delta.clip(lower=0)
    loss = -delta.clip(upper=0)
    avg_gain = gain.rolling(window=14, min_periods=14).mean()
    avg_loss = loss.rolling(window=14, min_periods=14).mean()
    rs = avg_gain / avg_loss
    pdf["rsi14"] = 100 - (100 / (1 + rs))

    # MACD (12/26/9 — το standard setup, εδώ σε ticks αντί για ημέρες)
    ema12 = pdf["price"].ewm(span=12, adjust=False).mean()
    ema26 = pdf["price"].ewm(span=26, adjust=False).mean()
    pdf["macd"] = ema12 - ema26
    pdf["macd_signal_line"] = pdf["macd"].ewm(span=9, adjust=False).mean()
    pdf["macd_hist"] = pdf["macd"] - pdf["macd_signal_line"]

    # Bollinger Bands (20 ticks, 2 τυπικές αποκλίσεις)
    sma20 = pdf["price"].rolling(window=20, min_periods=20).mean()
    std20 = pdf["price"].rolling(window=20, min_periods=20).std()
    pdf["bb_upper"] = sma20 + 2 * std20
    pdf["bb_lower"] = sma20 - 2 * std20

    return pdf

indicator_schema = StructType(
    silver_df.schema.fields + [
        StructField("rsi14", DoubleType()),
        StructField("macd", DoubleType()),
        StructField("macd_signal_line", DoubleType()),
        StructField("macd_hist", DoubleType()),
        StructField("bb_upper", DoubleType()),
        StructField("bb_lower", DoubleType()),
    ]
)

silver_df = silver_df.groupBy("symbol").applyInPandas(compute_indicators, schema=indicator_schema)

# Στρογγυλοποίηση, ίδιο στυλ με τα υπόλοιπα numeric columns
silver_df = silver_df \
    .withColumn("rsi14", F.round("rsi14", 4)) \
    .withColumn("macd", F.round("macd", 6)) \
    .withColumn("macd_signal_line", F.round("macd_signal_line", 6)) \
    .withColumn("macd_hist", F.round("macd_hist", 6)) \
    .withColumn("bb_upper", F.round("bb_upper", 4)) \
    .withColumn("bb_lower", F.round("bb_lower", 4))

# ── Step 5: Προσθήκη metadata ──────────────────────────────────────────────
print("\n[5/6] Προσθήκη metadata...")

silver_df = silver_df \
    .withColumn("processed_at", F.current_timestamp()) \
    .withColumn("layer", F.lit("silver"))

# ── Step 6: Γράψε Silver ───────────────────────────────────────────────────
print("\n[6/6] Γράφω Silver layer στη PostgreSQL...")

silver_df.write \
    .option("truncate", "true") \
    .jdbc(
        url=PG_URL,
        table="stock_prices_silver",
        mode="overwrite",
        properties=PG_PROPS
    )

final_count = silver_df.count()
print(f"\n✓ Silver layer: {final_count} rows")
print("\nSample data:")
silver_df.select("symbol", "price", "ma5", "ma20", "pct_change", "rsi14", "macd_hist", "event_time") \
         .orderBy("symbol", "event_time") \
         .show(10, truncate=False)

spark.stop()
print("=" * 50)
print("  Bronze → Silver COMPLETE")
print("=" * 50)



# RUN SPARK JOB
# docker exec finsight-spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages org.postgresql:postgresql:42.7.3 /opt/spark_jobs/bronze_to_silver.py
