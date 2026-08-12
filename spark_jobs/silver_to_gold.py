"""
Spark Job: Silver → Gold

Διαβάζει Silver layer και δημιουργεί aggregated metrics
έτοιμα για dashboard και AI analysis.

(ΝΕΟ) Το gold_symbol_snapshot τώρα περιλαμβάνει composite multi-indicator
recommendation (BUY/SELL/HOLD), συνδυάζοντας 4 δείκτες αντί μόνο για το
MA5 crossover — ίδια λογική "voting" με το αντίστοιχο πείραμα στο
Databricks (κάθε δείκτης ψηφίζει +1/-1/0, χρειάζονται τουλάχιστον 2/4 να
συμφωνούν για τελικό BUY/SELL, αλλιώς HOLD).
"""

from pyspark.sql import SparkSession
from pyspark.sql import functions as F
from pyspark.sql.window import Window

spark = SparkSession.builder \
    .appName("FinSight Silver to Gold") \
    .master("spark://spark-master:7077") \
    .config("spark.jars.packages", "org.postgresql:postgresql:42.7.3") \
    .config("spark.executor.memory", "512m") \
    .config("spark.driver.memory", "512m") \
    .getOrCreate()

spark.sparkContext.setLogLevel("WARN")

PG_URL = "jdbc:postgresql://finsight-postgres:5432/finsight_db"
PG_PROPS = {
    "user":     "finsight",
    "password": "finsight123",
    "driver":   "org.postgresql.Driver",
}

print("=" * 50)
print("  Silver → Gold transformation")
print("=" * 50)

# ── Διάβασε Silver ─────────────────────────────────────────────────────────
silver_df = spark.read.jdbc(url=PG_URL, table="stock_prices_silver", properties=PG_PROPS)
print(f"\nΔιάβασα {silver_df.count()} rows από Silver")

# ── Gold Table 1: Daily metrics per symbol ─────────────────────────────────
print("\nΔημιουργώ gold_daily_metrics...")

gold_daily = silver_df \
    .withColumn("date", F.to_date("event_time")) \
    .groupBy("symbol", "date") \
    .agg(
        F.min_by("price", "event_time").alias("open"),
        F.max("high").alias("high"),
        F.min("low").alias("low"),
        F.max_by("price", "event_time").alias("close"),
        F.sum("volume").alias("total_volume"),
        F.count("*").alias("tick_count"),
        F.avg("pct_change").alias("avg_pct_change"),
        F.stddev("price").alias("price_volatility"),
        F.last("ma5").alias("ma5"),
        F.last("ma20").alias("ma20"),
    ) \
    .withColumn("avg_pct_change",  F.round("avg_pct_change",  4)) \
    .withColumn("price_volatility", F.round("price_volatility", 4)) \
    .withColumn("processed_at", F.current_timestamp())

gold_daily.write \
    .option("truncate", "true") \
    .jdbc(
        url=PG_URL, table="gold_daily_metrics",
        mode="overwrite", properties=PG_PROPS
    )
print(f"✓ gold_daily_metrics: {gold_daily.count()} rows")

# ── Gold Table 2: Symbol comparison (latest snapshot) ─────────────────────
print("\nΔημιουργώ gold_symbol_snapshot...")

window_latest = Window.partitionBy("symbol").orderBy(F.desc("event_time"))

gold_snapshot = silver_df \
    .withColumn("rank", F.rank().over(window_latest)) \
    .filter(F.col("rank") == 1) \
    .select(
        "symbol", "price", "ma5", "ma20",
        "pct_change", "volume", "event_time",
        "rsi14", "macd", "macd_signal_line", "macd_hist",
        "bb_upper", "bb_lower",
    ) \
    .withColumn("ma5_signal",
        F.when(F.col("price") > F.col("ma5"), "BULLISH")
         .otherwise("BEARISH")
    )

# ── Composite multi-indicator score (ΝΕΟ) ──────────────────────────────────
# Κάθε δείκτης "ψηφίζει" +1 (bullish), -1 (bearish), ή 0 (ουδέτερος/άγνωστος
# ακόμα — π.χ. RSI χρειάζεται 14 ticks ιστορικού πριν έχει τιμή).
gold_snapshot = gold_snapshot \
    .withColumn("ma_vote",
        F.when(F.col("ma5") > F.col("ma20"), 1)
         .when(F.col("ma5") < F.col("ma20"), -1)
         .otherwise(0)
    ) \
    .withColumn("rsi_vote",
        F.when(F.col("rsi14") < 30, 1)
         .when(F.col("rsi14") > 70, -1)
         .otherwise(0)
    ) \
    .withColumn("macd_vote",
        F.when(F.col("macd_hist") > 0, 1)
         .when(F.col("macd_hist") < 0, -1)
         .otherwise(0)
    ) \
    .withColumn("bb_vote",
        F.when(F.col("price") < F.col("bb_lower"), 1)
         .when(F.col("price") > F.col("bb_upper"), -1)
         .otherwise(0)
    ) \
    .withColumn("composite_score",
        F.col("ma_vote") + F.col("rsi_vote") + F.col("macd_vote") + F.col("bb_vote")
    ) \
    .withColumn("recommendation",
        F.when(F.col("composite_score") >= 2, "BUY")
         .when(F.col("composite_score") <= -2, "SELL")
         .otherwise("HOLD")
    ) \
    .withColumn("processed_at", F.current_timestamp())

gold_snapshot.write \
    .option("truncate", "true") \
    .jdbc(
        url=PG_URL, table="gold_symbol_snapshot",
        mode="overwrite", properties=PG_PROPS
    )
print(f"✓ gold_symbol_snapshot: {gold_snapshot.count()} rows")

print("\nLatest snapshot:")
gold_snapshot.select(
    "symbol", "price", "ma5_signal", "rsi14", "macd_hist",
    "composite_score", "recommendation"
).show(truncate=False)

spark.stop()
print("=" * 50)
print("  Silver → Gold COMPLETE")
print("=" * 50)



# spark jobs http://localhost:8082

# RUN SPARK JOB docker exec finsight-spark-master /opt/spark/bin/spark-submit --master spark://spark-master:7077 --packages org.postgresql:postgresql:42.7.3 /opt/spark_jobs/silver_to_gold.py

# CHECKS
#docker exec finsight-postgres psql -U finsight -d finsight_db -c "SELECT count(*) as bronze FROM stock_prices; "
#docker exec finsight-postgres psql -U finsight -d finsight_db -c "SELECT count(*) as silver FROM stock_prices_silver;"
#docker exec finsight-postgres psql -U finsight -d finsight_db -c "SELECT symbol, price, ma5, ma20, pct_change, rsi14, macd_hist FROM stock_prices_silver ORDER BY event_time DESC LIMIT 5;"
#docker exec finsight-postgres psql -U finsight -d finsight_db -c "SELECT symbol, price, ma5_signal, composite_score, recommendation FROM gold_symbol_snapshot;"
