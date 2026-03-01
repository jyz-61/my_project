# Section 3 — ETL Pipeline Development
# PySpark Core Concepts → goes into src/transformations.py
# This is my library of reusable transforms — window functions, joins,
# aggregations, broadcast joins, caching.

from pyspark.sql import SparkSession
from pyspark.sql.functions import col, when, count, avg, stddev, broadcast
from pyspark.sql.window import Window
from pyspark.sql.functions import rank, lag
from delta import configure_spark_with_delta_pip

builder = (
    SparkSession.builder.appName("Transformations")
    .master("local[*]")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    )
)

spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


# ── READ DATA ─────────────────────────────────────────────────────────────────


def read_csv(path: str):
    """Read CSV file into DataFrame."""
    return spark.read.option("header", True).option("inferSchema", True).csv(path)


def read_delta(path: str):
    """Read Delta table into DataFrame."""
    return spark.read.format("delta").load(path)


# ── TRANSFORMATIONS ───────────────────────────────────────────────────────────


def filter_high_value(df, threshold: float = 1000.0):
    """Add is_high_value column — True if amount exceeds threshold."""
    return df.withColumn(
        "is_high_value", when(col("amount") > threshold, True).otherwise(False)
    )


def aggregate_by_category(df):
    """Group by category and compute row count, avg and std of amount."""
    return df.groupBy("category").agg(
        count("*").alias("row_count"),
        avg("amount").alias("avg_amount"),
        stddev("amount").alias("std_amount"),
    )


def add_window_features(df):
    """
    Add window function columns per customer ordered by date.
    - prev_amount: previous transaction amount
    - rank: rank of transaction within customer
    These are advanced features — very impressive to mention in interviews.
    """
    window = Window.partitionBy("customer_id").orderBy("transaction_date")
    df = df.withColumn("prev_amount", lag("amount", 1).over(window))
    df = df.withColumn("rank", rank().over(window))
    return df


def join_with_customers(df_transactions, df_customers):
    """Left join transactions with customer lookup table."""
    return df_transactions.join(df_customers, on="customer_id", how="left")


def broadcast_join(df_large, df_small, join_key: str):
    """
    Broadcast join — use when df_small is a small lookup table.
    Avoids expensive shuffle across cluster nodes.
    """
    return df_large.join(broadcast(df_small), join_key)


# ── WRITE DATA ────────────────────────────────────────────────────────────────


def write_delta(df, path: str, partition_col: str = None):
    """Write DataFrame to Delta format, optionally partitioned."""
    writer = df.write.format("delta").mode("overwrite")
    if partition_col:
        writer = writer.partitionBy(partition_col)
    writer.save(path)
    print(f"Written to {path}")


# ── PERFORMANCE OPTIMIZATION ──────────────────────────────────────────────────


def cache_dataframe(df):
    """Cache DataFrame in memory for reuse — trigger with count()."""
    df.cache()
    df.count()  # Forces Spark to actually cache now
    return df


def repartition_by_key(df, n_partitions: int, key_col: str):
    """Repartition DataFrame by key column for optimized writes."""
    return df.repartition(n_partitions, key_col)


# ── DEMO — runs only when you execute this file directly ──────────────────────
if __name__ == "__main__":
    df = read_csv("data/raw/transactions.csv")
    print("Raw data:")
    df.show()

    df = filter_high_value(df, threshold=100.0)
    print("With high value flag:")
    df.show()

    df_agg = aggregate_by_category(df)
    print("Aggregated by category:")
    df_agg.show()

    df = add_window_features(df)
    print("With window features:")
    df.show()

    print("✅ Transformations demo complete!")
