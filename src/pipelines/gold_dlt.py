"""
Gold Layer — Delta Live Tables pipeline
Business aggregations with SLA monitoring integrated post-write.
"""
import os
import dlt
from pyspark.sql import functions as F
from src.agents.sla_monitor import SLAMonitorAgent, SLADefinition
from src.monitoring.mlflow_logger import dq_run

ALERT_WEBHOOK = os.getenv("ALERT_WEBHOOK_URL", "")

sla_monitor = SLAMonitorAgent(spark=spark, alert_webhook_url=ALERT_WEBHOOK)  # noqa: F821

DAILY_ORDERS_SLA = SLADefinition(
    pipeline_name="gold_daily_order_summary",
    max_duration_minutes=15,
    expected_row_count_min=100,
    freshness_threshold_minutes=30,
)


@dlt.table(
    name="gold_daily_order_summary",
    comment="Daily order aggregations — Gold layer for BI and reporting",
    table_properties={"quality": "gold", "pipelines.autoOptimize.managed": "true"},
)
def gold_daily_order_summary():
    sla_monitor.start_timer(DAILY_ORDERS_SLA.pipeline_name)

    df = (
        dlt.read("silver_orders")
        .groupBy(F.to_date("order_date").alias("order_day"), "status")
        .agg(
            F.count("order_id").alias("order_count"),
            F.sum("order_amount").alias("total_revenue"),
            F.avg("order_amount").alias("avg_order_value"),
            F.countDistinct("customer_id").alias("unique_customers"),
        )
        .withColumn("__dq_gold_processed_at", F.current_timestamp())
    )

    elapsed = sla_monitor.stop_timer(DAILY_ORDERS_SLA.pipeline_name)

    with dq_run("gold_sla_check"):
        sla_monitor.evaluate(
            sla=DAILY_ORDERS_SLA,
            elapsed_minutes=elapsed,
            table_name="main.gold.gold_daily_order_summary",
        )

    return df


@dlt.table(
    name="gold_customer_metrics",
    comment="Customer-level lifetime value and order frequency metrics",
    table_properties={"quality": "gold"},
)
def gold_customer_metrics():
    return (
        dlt.read("silver_orders")
        .groupBy("customer_id")
        .agg(
            F.count("order_id").alias("total_orders"),
            F.sum("order_amount").alias("lifetime_value"),
            F.avg("order_amount").alias("avg_order_value"),
            F.min("order_date").alias("first_order_date"),
            F.max("order_date").alias("last_order_date"),
        )
        .withColumn("__dq_gold_processed_at", F.current_timestamp())
    )
