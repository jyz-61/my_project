import numpy as np
import pandas as pd
import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import DoubleType, StringType, StructField, StructType

# ── SPARK SESSION ─────────────────────────────────────────────────────────────


@pytest.fixture(scope="session")
def spark():
    spark = SparkSession.builder.appName("TestQuality").master("local[2]").getOrCreate()
    spark.sparkContext.setLogLevel("ERROR")
    return spark


# ── SCHEMA ────────────────────────────────────────────────────────────────────

SCHEMA = StructType(
    [
        StructField("transaction_id", StringType()),
        StructField("customer_id", StringType()),
        StructField("amount", DoubleType()),
    ]
)


# ── TESTS ─────────────────────────────────────────────────────────────────────


def test_dq_detects_nulls(spark):
    """DQ check must count null amounts correctly."""
    data = [("T001", "C1", 100.0), ("T002", "C2", None), ("T003", "C3", None)]
    df = spark.createDataFrame(data, SCHEMA)

    from pyspark.sql.functions import col

    null_count = df.filter(col("amount").isNull()).count()

    assert null_count == 2, f"Expected 2 nulls, got {null_count}"
    print("✅ test_dq_detects_nulls passed")


def test_dq_detects_duplicates(spark):
    """DQ check must count duplicates correctly."""
    data = [("T001", "C1", 100.0), ("T001", "C1", 100.0), ("T002", "C2", 50.0)]
    df = spark.createDataFrame(data, SCHEMA)

    total = df.count()
    unique = df.dropDuplicates(["transaction_id"]).count()
    dupe_count = total - unique

    assert dupe_count == 1, f"Expected 1 duplicate, got {dupe_count}"
    print("✅ test_dq_detects_duplicates passed")


def test_dq_detects_negative_amounts(spark):
    """DQ check must flag negative amounts."""
    from pyspark.sql.functions import col

    data = [("T001", "C1", 100.0), ("T002", "C2", -50.0), ("T003", "C3", -10.0)]
    df = spark.createDataFrame(data, SCHEMA)

    negative_count = df.filter(col("amount") < 0).count()

    assert negative_count == 2, f"Expected 2 negative amounts, got {negative_count}"
    print("✅ test_dq_detects_negative_amounts passed")


def test_dq_clean_data_passes_all_checks(spark):
    """Perfectly clean data must have zero issues."""
    from pyspark.sql.functions import col

    data = [("T001", "C1", 100.0), ("T002", "C2", 200.0), ("T003", "C3", 300.0)]
    df = spark.createDataFrame(data, SCHEMA)

    null_count = df.filter(col("amount").isNull()).count()
    dupe_count = df.count() - df.dropDuplicates(["transaction_id"]).count()
    negative_count = df.filter(col("amount") < 0).count()

    assert null_count == 0
    assert dupe_count == 0
    assert negative_count == 0
    print("✅ test_dq_clean_data_passes_all_checks passed")


def test_anomaly_zscore_flags_outlier(spark):
    """Z-score must flag extreme outliers correctly."""
    from pyspark.sql.functions import abs as spark_abs
    from pyspark.sql.functions import avg, col, stddev

    # 9 tightly clustered values + 1 massive outlier
    data = [
        ("T001", "C1", 10.0),
        ("T002", "C2", 11.0),
        ("T003", "C3", 10.5),
        ("T004", "C1", 10.2),
        ("T005", "C2", 10.8),
        ("T006", "C3", 11.2),
        ("T007", "C1", 10.1),
        ("T008", "C2", 10.9),
        ("T009", "C3", 10.3),
        ("T010", "C1", 9999.0),  # massive outlier — z-score will be very high
    ]
    df = spark.createDataFrame(data, SCHEMA)

    stats = df.agg(
        avg("amount").alias("mean"), stddev("amount").alias("std")
    ).collect()[0]

    df_scored = df.withColumn(
        "z_score", spark_abs((col("amount") - stats["mean"]) / stats["std"])
    ).withColumn("is_anomaly", col("z_score") > 2.0)

    anomaly_count = df_scored.filter(col("is_anomaly")).count()
    assert anomaly_count == 1, f"Expected 1 anomaly, got {anomaly_count}"
    print("✅ test_anomaly_zscore_flags_outlier passed")


def test_ks_detects_drift(spark):
    """KS test must flag significantly different distributions as drift."""
    from scipy.stats import ks_2samp

    # Reference data — normal income distribution
    reference = pd.Series(np.random.normal(50000, 10000, 500))

    # Production data — shifted distribution (drift)
    production = pd.Series(np.random.normal(90000, 10000, 500))

    stat, p_value = ks_2samp(reference, production)

    assert p_value < 0.05, f"Expected drift detected, got p={p_value:.4f}"
    print(f"✅ test_ks_detects_drift passed — KS stat: {stat:.4f}, p: {p_value:.4f}")


def test_ks_no_drift_same_distribution(spark):
    """KS test must NOT flag same distribution as drift."""
    from scipy.stats import ks_2samp

    np.random.seed(42)
    # Both from same distribution — no drift
    reference = pd.Series(np.random.normal(50000, 10000, 500))
    production = pd.Series(np.random.normal(50000, 10000, 500))

    stat, p_value = ks_2samp(reference, production)

    assert p_value > 0.05, f"Expected no drift, got p={p_value:.4f}"
    print(f"✅ test_ks_no_drift_same_distribution passed — p: {p_value:.4f}")
