from pyspark.sql import SparkSession
from delta import configure_spark_with_delta_pip
from pyspark.sql.functions import col, current_timestamp, to_date, trim, upper
from pyspark.sql.types import (
    StructType,
    StructField,
    StringType,
    DoubleType,
    IntegerType,
)

builder = (
    SparkSession.builder.appName("LocalPipeline")
    .master("local[*]")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    )
)

spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


# ── BRONZE LAYER ──────────────────────────────────────────────────────────────
def ingest_to_bronze(source_path: str, bronze_path: str):
    """Load raw CSV into Bronze Delta table with ingestion timestamp."""
    df_raw = (
        spark.read.option("header", True).option("inferSchema", True).csv(source_path)
    )

    df_bronze = df_raw.withColumn("_ingestion_timestamp", current_timestamp())

    df_bronze.write.format("delta").mode("append").save(bronze_path)
    print(f"Bronze: {df_bronze.count()} rows written")


# ── SILVER LAYER ──────────────────────────────────────────────────────────────
def bronze_to_silver(bronze_path: str, silver_path: str):
    """Clean and standardize Bronze data into Silver."""
    df = spark.read.format("delta").load(bronze_path)

    df_silver = (
        df.dropDuplicates(["transaction_id"])
        .filter(col("amount").isNotNull())
        .filter(col("amount") > 0)
        .withColumn("customer_id", trim(upper(col("customer_id"))))
        .withColumn("transaction_date", to_date(col("transaction_date"), "yyyy-MM-dd"))
        .drop("_ingestion_timestamp")
    )

    df_silver.write.format("delta").mode("overwrite").option(
        "overwriteSchema", True
    ).save(silver_path)
    print(f"Silver: {df_silver.count()} rows written")


# ── GOLD LAYER ────────────────────────────────────────────────────────────────
def silver_to_gold(silver_path: str, gold_path: str):
    """Aggregate Silver into Gold — daily revenue per customer."""
    df = spark.read.format("delta").load(silver_path)

    df_gold = (
        df.groupBy("customer_id", "transaction_date")
        .agg({"amount": "sum", "transaction_id": "count"})
        .withColumnRenamed("sum(amount)", "total_revenue")
        .withColumnRenamed("count(transaction_id)", "transaction_count")
    )

    df_gold.write.format("delta").mode("overwrite").save(gold_path)
    print(f"Gold: {df_gold.count()} rows written")


# ── RUN ───────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    ingest_to_bronze("data/raw/transactions.csv", "delta/bronze/transactions")
    bronze_to_silver("delta/bronze/transactions", "delta/silver/transactions")
    silver_to_gold("delta/silver/transactions", "delta/gold/daily_revenue")
    print("✅ Pipeline complete!")
