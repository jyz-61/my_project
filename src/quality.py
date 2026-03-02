from pyspark.sql import SparkSession
from pyspark.sql.functions import abs as spark_abs
from pyspark.sql.functions import avg, col, stddev
from pyspark.sql.types import DateType, DoubleType, StringType, StructField, StructType

from delta import configure_spark_with_delta_pip

builder = (
    SparkSession.builder.appName("QualityChecks")
    .master("local[*]")
    .config("spark.sql.extensions", "io.delta.sql.DeltaSparkSessionExtension")
    .config(
        "spark.sql.catalog.spark_catalog",
        "org.apache.spark.sql.delta.catalog.DeltaCatalog",
    )
)

spark = configure_spark_with_delta_pip(builder).getOrCreate()
spark.sparkContext.setLogLevel("ERROR")


# ── SCHEMA VALIDATION ─────────────────────────────────────────────────────────

EXPECTED_SCHEMA = StructType(
    [
        StructField("transaction_id", StringType(), nullable=False),
        StructField("customer_id", StringType(), nullable=False),
        StructField("amount", DoubleType(), nullable=False),
        StructField("transaction_date", DateType(), nullable=False),
    ]
)


def validate_schema(df, expected_schema):
    """Assert DataFrame contains all expected columns with correct types."""
    actual_fields = {f.name: str(f.dataType) for f in df.schema.fields}
    expected_fields = {f.name: str(f.dataType) for f in expected_schema.fields}

    missing = set(expected_fields.keys()) - set(actual_fields.keys())
    type_mismatches = {
        k: (expected_fields[k], actual_fields[k])
        for k in expected_fields
        if k in actual_fields and expected_fields[k] != actual_fields[k]
    }

    if missing:
        raise ValueError(f"Missing columns: {missing}")
    if type_mismatches:
        raise ValueError(f"Type mismatches: {type_mismatches}")
    print("✅ Schema validation passed")


# ── DATA QUALITY CHECKS ───────────────────────────────────────────────────────


def run_dq_checks(df, table_name: str) -> dict:
    """
    Run comprehensive data quality checks.
    Returns a report dictionary with results.
    """
    total_rows = df.count()
    report = {"table": table_name, "total_rows": total_rows, "checks": {}}

    # Null checks per column
    for col_name in df.columns:
        null_count = df.filter(col(col_name).isNull()).count()
        null_pct = round(null_count / total_rows * 100, 2) if total_rows > 0 else 0
        report["checks"][f"{col_name}_null_pct"] = null_pct

    # Duplicate check
    dupe_count = total_rows - df.dropDuplicates(["transaction_id"]).count()
    report["checks"]["duplicate_rows"] = dupe_count

    # Negative amount check
    negative_amounts = df.filter(col("amount") < 0).count()
    report["checks"]["negative_amounts"] = negative_amounts

    # Print summary
    print(f"\n📊 DQ Report for: {table_name}")
    print(f"Total rows: {total_rows}")
    for check, value in report["checks"].items():
        status = "✅" if value == 0 else "⚠️"
        print(f"{status} {check}: {value}")

    return report


# ── ANOMALY DETECTION (Z-SCORE IN PYSPARK) ───────────────────────────────────


def detect_anomalies_pyspark(df, value_col: str):
    """
    Z-score anomaly detection in PySpark.
    Flags rows where value is more than 3 standard deviations from mean.
    """
    stats_df = df.agg(
        avg(value_col).alias("mean"), stddev(value_col).alias("std")
    ).collect()[0]

    mean_val = stats_df["mean"]
    std_val = stats_df["std"]

    df_with_zscore = df.withColumn(
        "z_score", spark_abs((col(value_col) - mean_val) / std_val)
    ).withColumn("is_anomaly", col("z_score") > 3.0)

    anomaly_count = df_with_zscore.filter(col("is_anomaly")).count()
    print(f"\n🔍 Anomaly Detection on '{value_col}':")
    print(f"Mean: {mean_val:.2f}, Std: {std_val:.2f}")
    print(f"Anomalies found: {anomaly_count}")

    return df_with_zscore


# ── DEMO ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    df = spark.read.format("delta").load("delta/silver/transactions")

    # Run DQ checks
    run_dq_checks(df, "silver_transactions")

    # Run anomaly detection
    df_checked = detect_anomalies_pyspark(df, "amount")
    df_checked.select("transaction_id", "amount", "z_score", "is_anomaly").show()

    print("\n✅ Quality checks complete!")
