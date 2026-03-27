import logging
from contextlib import contextmanager
from datetime import datetime
import mlflow

logger = logging.getLogger(__name__)


@contextmanager
def dq_run(pipeline_name: str, tags: dict | None = None):
    """
    Context manager that wraps a data quality pipeline execution in an MLflow run.
    Automatically logs start/end times, pipeline name, and any unhandled exceptions.

    Usage:
        with dq_run("silver_orders") as run:
            # your pipeline code
            mlflow.log_metric("anomaly_count", 3)
    """
    run_tags = {
        "pipeline": pipeline_name,
        "env": "production",
        "started_at": datetime.utcnow().isoformat(),
        **(tags or {}),
    }
    with mlflow.start_run(run_name=pipeline_name, tags=run_tags) as run:
        logger.info("MLflow run started: %s (run_id=%s)", pipeline_name, run.info.run_id)
        try:
            yield run
            mlflow.set_tag("status", "success")
        except Exception as e:
            mlflow.set_tag("status", "failed")
            mlflow.set_tag("error", str(e))
            logger.error("Pipeline %s failed: %s", pipeline_name, e)
            raise
        finally:
            mlflow.set_tag("ended_at", datetime.utcnow().isoformat())
            logger.info("MLflow run ended: %s", pipeline_name)


def log_dq_summary(
    pipeline_name: str,
    total_rows: int,
    anomalous_rows: int,
    quarantined_rows: int,
    drift_detected: bool,
    sla_breached: bool,
):
    """Log a standardised DQ summary block to the active MLflow run."""
    mlflow.log_metrics({
        f"{pipeline_name}.total_rows":      total_rows,
        f"{pipeline_name}.anomalous_rows":  anomalous_rows,
        f"{pipeline_name}.quarantined_rows": quarantined_rows,
        f"{pipeline_name}.anomaly_rate":    anomalous_rows / max(total_rows, 1),
        f"{pipeline_name}.drift_detected":  int(drift_detected),
        f"{pipeline_name}.sla_breached":    int(sla_breached),
    })
    logger.info(
        "DQ Summary [%s] | rows=%d anomalous=%d quarantined=%d drift=%s sla_breach=%s",
        pipeline_name, total_rows, anomalous_rows, quarantined_rows, drift_detected, sla_breached,
    )
