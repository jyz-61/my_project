import os
import shutil

import pytest
from pyspark.sql import SparkSession

from delta import configure_spark_with_delta_pip

# ── SPARK SESSION ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def spark():
    builder = (
        SparkSession.builder.appName("IntegrationTests")
        .master("local[2]")
        .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
        .config(
            "spark.sql.catalog.spark_catalog",
            "org.apache.spark.sql.delta.catalog.DeltaCatalog",
        )
    )
    spark = configure_spark_with_delta_pip(builder).getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ── TEST DATA PATHS ───────────────────────────────────────────────────────────

TEST_CSV = "data/raw/transactions.csv"
BRONZE_PATH = "delta/test/bronze"
SILVER_PATH = "delta/test/silver"
GOLD_PATH = "delta/test/gold"


# ── CLEANUP FIXTURE ───────────────────────────────────────────────────────────


@pytest.fixture(autouse=True)
def cleanup():
    """Delete test Delta folders before and after each test."""
    for path in [BRONZE_PATH, SILVER_PATH, GOLD_PATH]:
        if os.path.exists(path):
            shutil.rmtree(path)
    yield
    for path in [BRONZE_PATH, SILVER_PATH, GOLD_PATH]:
        if os.path.exists(path):
            shutil.rmtree(path)


# ── INTEGRATION TESTS ─────────────────────────────────────────────────────────


def test_bronze_ingestion_row_count(spark):
    """Bronze must ingest all rows from CSV including duplicates."""
    from src.pipeline import ingest_to_bronze

    ingest_to_bronze(TEST_CSV, BRONZE_PATH)

    df_bronze = spark.read.format("delta").load(BRONZE_PATH)
    assert (
        df_bronze.count() == 11
    ), f"Expected 11 rows in Bronze, got {df_bronze.count()}"
    print("✅ test_bronze_ingestion_row_count passed")


def test_silver_deduplicates_from_bronze(spark):
    """Silver must have fewer rows than Bronze due to deduplication."""
    from src.pipeline import bronze_to_silver, ingest_to_bronze

    ingest_to_bronze(TEST_CSV, BRONZE_PATH)
    bronze_to_silver(BRONZE_PATH, SILVER_PATH)

    df_bronze = spark.read.format("delta").load(BRONZE_PATH)
    df_silver = spark.read.format("delta").load(SILVER_PATH)

    assert (
        df_silver.count() < df_bronze.count()
    ), "Silver must have fewer rows than Bronze"
    assert (
        df_silver.count() == 10
    ), f"Expected 10 rows in Silver, got {df_silver.count()}"
    print("✅ test_silver_deduplicates_from_bronze passed")


def test_gold_has_correct_columns(spark):
    """Gold must contain total_revenue and transaction_count columns."""
    from src.pipeline import bronze_to_silver, ingest_to_bronze, silver_to_gold

    ingest_to_bronze(TEST_CSV, BRONZE_PATH)
    bronze_to_silver(BRONZE_PATH, SILVER_PATH)
    silver_to_gold(SILVER_PATH, GOLD_PATH)

    df_gold = spark.read.format("delta").load(GOLD_PATH)

    assert "total_revenue" in df_gold.columns, "Gold missing total_revenue column"
    assert (
        "transaction_count" in df_gold.columns
    ), "Gold missing transaction_count column"
    print("✅ test_gold_has_correct_columns passed")


def test_full_pipeline_end_to_end(spark):
    """Full pipeline Bronze→Silver→Gold must complete without errors."""
    from src.pipeline import bronze_to_silver, ingest_to_bronze, silver_to_gold

    ingest_to_bronze(TEST_CSV, BRONZE_PATH)
    bronze_to_silver(BRONZE_PATH, SILVER_PATH)
    silver_to_gold(SILVER_PATH, GOLD_PATH)

    df_gold = spark.read.format("delta").load(GOLD_PATH)

    assert df_gold.count() > 0, "Gold table must not be empty"
    assert "customer_id" in df_gold.columns
    assert "total_revenue" in df_gold.columns
    print("✅ test_full_pipeline_end_to_end passed")
