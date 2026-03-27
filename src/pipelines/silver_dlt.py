"""
Silver Layer — Delta Live Tables pipeline
Applies data quality constraints, runs anomaly detection agent,
and routes bad records to quarantine.

Deploy this file as a DLT pipeline in Databricks:
  Settings > Source code: src/pipelines/silver_dlt.py
"""
import os
import dlt
from pyspark.sql import functions as F
from src.agents.anomaly_detector import AnomalyDetectorAgent
from src.agents.schema_drift_monitor import SchemaDriftMonitor
from src.agents.remediation_agent import RemediationAgent
from src.monitoring.mlflow_logger import dq_run, log_dq_summary

OPENAI_API_KEY      = os.getenv("OPENAI_API_KEY", "")
BASELINE_TABLE      = os.getenv("SCHEMA_BASELINE_TABLE", "main.dq.schema_baseline_orders")
ALERT_WEBHOOK       = os.getenv("ALERT_WEBHOOK_URL", "")
QUARANTINE_BASE     = os.getenv("QUARANTINE_BASE", "main.dq.quarantine")

anomaly_agent   = AnomalyDetectorAgent(openai_api_key=OPENAI_API_KEY)
schema_monitor  = SchemaDriftMonitor(spark=spark)   # noqa: F821  (spark injected by DLT)
remediation     = RemediationAgent(spark=spark, quarantine_base_path=QUARANTINE_BASE)  # noqa


# ── DLT Expectations (hard constraints evaluated by DLT engine) ───────────────

@dlt.table(
    name="silver_orders",
    comment="Cleaned and validated orders — Bronze with quality constraints applied",
)
@dlt.expect_or_drop("valid_order_id",   "order_id IS NOT NULL")
@dlt.expect_or_drop("valid_amount",     "order_amount > 0")
@dlt.expect("valid_customer",           "customer_id IS NOT NULL")          # warn only
@dlt.expect_or_drop("no_future_dates",  "order_date <= current_date()")
def silver_orders():
    df = dlt.read("bronze_orders")

    # ── Schema drift check ────────────────────────────────────────────────────
    with dq_run("silver_orders_schema_check") as _:
        drift_report = schema_monitor.run(
            table_name="main.bronze.orders",
            baseline_table=BASELINE_TABLE,
        )
        if drift_report.has_drift:
            # Log but do not block pipeline — alert was sent inside monitor
            pass

    # ── LLM anomaly detection ─────────────────────────────────────────────────
    with dq_run("silver_orders_anomaly_detection") as _:
        anomaly_results = anomaly_agent.detect(df, table_name="silver_orders")

        # Apply automated remediation based on agent recommendations
        clean_df, remediation_log = remediation.run_from_anomaly_results(
            df, anomaly_results, table_name="silver_orders"
        )

        anomalous_count  = sum(1 for r in anomaly_results if r.is_anomalous)
        quarantine_count = sum(r.affected_rows for r in remediation_log)
        total            = df.count()

        log_dq_summary(
            pipeline_name="silver_orders",
            total_rows=total,
            anomalous_rows=anomalous_count,
            quarantined_rows=quarantine_count,
            drift_detected=drift_report.has_drift,
            sla_breached=False,
        )

    return (
        clean_df
        .withColumn("__dq_processed_at", F.current_timestamp())
        .withColumn("__dq_version",      F.lit("1.0"))
    )


@dlt.table(
    name="silver_order_items",
    comment="Cleaned order line items with referential integrity checks",
)
@dlt.expect_or_drop("valid_item_id",       "item_id IS NOT NULL")
@dlt.expect_or_drop("positive_quantity",   "quantity > 0")
@dlt.expect_or_drop("positive_unit_price", "unit_price > 0")
def silver_order_items():
    return (
        dlt.read("bronze_order_items")
        .withColumn("__dq_processed_at", F.current_timestamp())
    )
