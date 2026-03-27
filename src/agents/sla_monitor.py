import logging
import time
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Optional, Callable
import requests
import mlflow
from pyspark.sql import SparkSession

logger = logging.getLogger(__name__)


@dataclass
class SLADefinition:
    pipeline_name: str
    max_duration_minutes: int
    expected_row_count_min: Optional[int] = None
    expected_row_count_max: Optional[int] = None
    freshness_threshold_minutes: Optional[int] = None


@dataclass
class SLAResult:
    pipeline: str
    breached: bool
    breach_type: Optional[str]      # "duration" | "row_count" | "freshness" | None
    actual_value: Optional[float]
    threshold: Optional[float]
    message: str
    timestamp: datetime


class SLAMonitorAgent:
    """
    Monitors pipeline execution time, output row counts, and data freshness
    against defined SLAs. Triggers webhook alerts on breach and logs all
    results to MLflow.
    """

    def __init__(
        self,
        spark: SparkSession,
        alert_webhook_url: Optional[str] = None,
    ):
        self.spark = spark
        self.alert_webhook_url = alert_webhook_url
        self._timers: dict[str, float] = {}

    # ── Timer helpers ─────────────────────────────────────────────────────────

    def start_timer(self, pipeline_name: str):
        self._timers[pipeline_name] = time.perf_counter()
        logger.info("SLA timer started for: %s", pipeline_name)

    def stop_timer(self, pipeline_name: str) -> float:
        """Returns elapsed minutes."""
        elapsed = (time.perf_counter() - self._timers.pop(pipeline_name, time.perf_counter())) / 60
        return elapsed

    # ── SLA checks ───────────────────────────────────────────────────────────

    def check_duration(self, sla: SLADefinition, elapsed_minutes: float) -> SLAResult:
        breached = elapsed_minutes > sla.max_duration_minutes
        return SLAResult(
            pipeline=sla.pipeline_name,
            breached=breached,
            breach_type="duration" if breached else None,
            actual_value=round(elapsed_minutes, 2),
            threshold=sla.max_duration_minutes,
            message=(
                f"Pipeline exceeded SLA: {elapsed_minutes:.1f} min > {sla.max_duration_minutes} min"
                if breached else
                f"Duration SLA met: {elapsed_minutes:.1f} min"
            ),
            timestamp=datetime.utcnow(),
        )

    def check_row_count(self, sla: SLADefinition, table_name: str) -> SLAResult:
        count = self.spark.read.table(table_name).count()
        breached = False
        msg = f"Row count: {count:,}"

        if sla.expected_row_count_min and count < sla.expected_row_count_min:
            breached = True
            msg = f"Row count {count:,} below minimum {sla.expected_row_count_min:,}"
        elif sla.expected_row_count_max and count > sla.expected_row_count_max:
            breached = True
            msg = f"Row count {count:,} exceeds maximum {sla.expected_row_count_max:,}"

        return SLAResult(
            pipeline=sla.pipeline_name,
            breached=breached,
            breach_type="row_count" if breached else None,
            actual_value=count,
            threshold=sla.expected_row_count_min or sla.expected_row_count_max,
            message=msg,
            timestamp=datetime.utcnow(),
        )

    def check_freshness(self, sla: SLADefinition, table_name: str, ts_col: str = "_commit_timestamp") -> SLAResult:
        if not sla.freshness_threshold_minutes:
            return SLAResult(
                pipeline=sla.pipeline_name, breached=False,
                breach_type=None, actual_value=None, threshold=None,
                message="No freshness SLA defined", timestamp=datetime.utcnow(),
            )

        from pyspark.sql import functions as F
        latest = (
            self.spark.read.table(table_name)
            .agg(F.max(ts_col).alias("latest"))
            .collect()[0]["latest"]
        )
        age_minutes = (datetime.utcnow() - latest).total_seconds() / 60 if latest else float("inf")
        breached = age_minutes > sla.freshness_threshold_minutes

        return SLAResult(
            pipeline=sla.pipeline_name,
            breached=breached,
            breach_type="freshness" if breached else None,
            actual_value=round(age_minutes, 2),
            threshold=sla.freshness_threshold_minutes,
            message=(
                f"Data stale: {age_minutes:.1f} min old (threshold: {sla.freshness_threshold_minutes} min)"
                if breached else f"Freshness OK: {age_minutes:.1f} min old"
            ),
            timestamp=datetime.utcnow(),
        )

    # ── Alert & logging ───────────────────────────────────────────────────────

    def _send_alert(self, result: SLAResult):
        if not self.alert_webhook_url:
            return
        payload = {
            "text": f":red_circle: *SLA BREACH* — `{result.pipeline}`\n"
                    f"Type: `{result.breach_type}` | {result.message}\n"
                    f"Time: {result.timestamp.isoformat()}Z",
        }
        try:
            requests.post(self.alert_webhook_url, json=payload, timeout=5)
        except Exception as e:
            logger.error("Failed to send SLA alert: %s", e)

    def evaluate(self, sla: SLADefinition, elapsed_minutes: float, table_name: str) -> list[SLAResult]:
        """Run all SLA checks, log to MLflow, alert on breach."""
        results = [
            self.check_duration(sla, elapsed_minutes),
            self.check_row_count(sla, table_name),
            self.check_freshness(sla, table_name),
        ]
        for r in results:
            if r.actual_value is not None:
                mlflow.log_metric(f"{sla.pipeline_name}.sla.{r.breach_type or 'ok'}", int(r.breached))
            if r.breached:
                logger.warning("SLA BREACH | %s", r.message)
                self._send_alert(r)
            else:
                logger.info("SLA OK | %s", r.message)
        return results
