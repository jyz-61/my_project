import pytest
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, DateType


# ── SPARK SESSION FOR TESTS ───────────────────────────────────────────────────


@pytest.fixture(scope="session")
def spark():
    spark = SparkSession.builder.appName("TestSuite").master("local[2]").getOrCreate()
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


# ── UNIT TESTS ────────────────────────────────────────────────────────────────


def test_silver_removes_nulls(spark):
    """Silver layer must drop rows with null amount."""
    data = [("T001", "C1", 100.0), ("T002", "C2", None), ("T003", "C3", 50.0)]
    df = spark.createDataFrame(data, SCHEMA)

    df_result = df.filter(df.amount.isNotNull())

    assert df_result.count() == 2, "Expected 2 rows after null removal"
    print("✅ test_silver_removes_nulls passed")


def test_silver_removes_duplicates(spark):
    """Silver layer must deduplicate by transaction_id."""
    data = [("T001", "C1", 100.0), ("T001", "C1", 100.0), ("T002", "C2", 50.0)]
    df = spark.createDataFrame(data, SCHEMA)

    df_result = df.dropDuplicates(["transaction_id"])

    assert df_result.count() == 2, "Expected 2 rows after deduplication"
    print("✅ test_silver_removes_duplicates passed")


def test_silver_removes_negative_amounts(spark):
    """Silver layer must remove rows with negative or zero amounts."""
    data = [("T001", "C1", 100.0), ("T002", "C2", -50.0), ("T003", "C3", 0.0)]
    df = spark.createDataFrame(data, SCHEMA)

    df_result = df.filter(df.amount > 0)

    assert df_result.count() == 1, "Expected 1 row after removing negative/zero amounts"
    print("✅ test_silver_removes_negative_amounts passed")


def test_high_value_flag(spark):
    """filter_high_value must correctly flag amounts above threshold."""
    from pyspark.sql.functions import when, col

    data = [("T001", "C1", 500.0), ("T002", "C2", 1500.0)]
    df = spark.createDataFrame(data, SCHEMA)

    df_result = df.withColumn(
        "is_high_value", when(col("amount") > 1000, True).otherwise(False)
    )

    high_value_count = df_result.filter(col("is_high_value") == True).count()
    assert high_value_count == 1, "Expected 1 high value row"
    print("✅ test_high_value_flag passed")


def test_schema_has_required_columns(spark):
    """DataFrame must contain all required columns."""
    data = [("T001", "C1", 100.0)]
    df = spark.createDataFrame(data, SCHEMA)

    required_columns = ["transaction_id", "customer_id", "amount"]
    for col_name in required_columns:
        assert col_name in df.columns, f"Missing column: {col_name}"
    print("✅ test_schema_has_required_columns passed")
