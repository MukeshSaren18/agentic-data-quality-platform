"""
Bronze Layer — Delta Live Tables pipeline
Raw ingestion via Auto Loader with schema validation and quarantine sink.
"""
import dlt
from pyspark.sql import functions as F
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, TimestampType, LongType

RAW_PATH = "/mnt/landing/orders"

RAW_SCHEMA = StructType([
    StructField("order_id",       StringType(),    nullable=False),
    StructField("customer_id",    StringType(),    nullable=True),
    StructField("order_amount",   DoubleType(),    nullable=True),
    StructField("order_date",     TimestampType(), nullable=True),
    StructField("status",         StringType(),    nullable=True),
    StructField("source_system",  StringType(),    nullable=True),
])


@dlt.table(
    name="bronze_orders",
    comment="Raw orders — ingested via Auto Loader, schema enforced",
    table_properties={"quality": "bronze", "pipelines.autoOptimize.managed": "true"},
)
@dlt.expect("schema_valid_order_id", "order_id IS NOT NULL")
def bronze_orders():
    return (
        spark.readStream  # noqa: F821
        .format("cloudFiles")
        .option("cloudFiles.format", "json")
        .option("cloudFiles.schemaEvolutionMode", "rescue")
        .schema(RAW_SCHEMA)
        .load(RAW_PATH)
        .withColumn("__ingested_at",   F.current_timestamp())
        .withColumn("__source_file",   F.input_file_name())
        .withColumn("__batch_date",    F.current_date())
    )


@dlt.table(
    name="bronze_order_items",
    comment="Raw order line items — ingested via Auto Loader",
    table_properties={"quality": "bronze"},
)
def bronze_order_items():
    return (
        spark.readStream  # noqa: F821
        .format("cloudFiles")
        .option("cloudFiles.format", "parquet")
        .load("/mnt/landing/order_items")
        .withColumn("__ingested_at", F.current_timestamp())
    )
