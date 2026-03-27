import logging
from dataclasses import dataclass, field
from pyspark.sql import SparkSession
from pyspark.sql.types import StructType
import mlflow

logger = logging.getLogger(__name__)


@dataclass
class DriftReport:
    table: str
    added_columns: list[str] = field(default_factory=list)
    removed_columns: list[str] = field(default_factory=list)
    type_changes: list[dict] = field(default_factory=list)
    nullable_changes: list[dict] = field(default_factory=list)
    has_drift: bool = False

    def summary(self) -> str:
        if not self.has_drift:
            return f"[{self.table}] No schema drift detected."
        parts = []
        if self.added_columns:
            parts.append(f"Added: {self.added_columns}")
        if self.removed_columns:
            parts.append(f"Removed: {self.removed_columns}")
        if self.type_changes:
            parts.append(f"Type changes: {self.type_changes}")
        if self.nullable_changes:
            parts.append(f"Nullable changes: {self.nullable_changes}")
        return f"[{self.table}] Schema drift detected — " + " | ".join(parts)


class SchemaDriftMonitor:
    """
    Compares the live schema of a Delta table against a stored baseline
    (either from Unity Catalog or a serialised JSON schema) and produces
    a DriftReport. Logs drift metrics to MLflow.
    """

    def __init__(self, spark: SparkSession):
        self.spark = spark

    def _schema_to_dict(self, schema: StructType) -> dict[str, dict]:
        return {
            f.name: {"type": str(f.dataType), "nullable": f.nullable}
            for f in schema.fields
        }

    def get_live_schema(self, table_name: str) -> dict[str, dict]:
        """Read schema directly from the live Delta table."""
        df = self.spark.read.table(table_name)
        return self._schema_to_dict(df.schema)

    def load_baseline(self, baseline_table: str) -> dict[str, dict]:
        """
        Load baseline schema from Unity Catalog or a Delta schema-registry table.
        The registry table should have columns: col_name, col_type, nullable.
        """
        try:
            rows = (
                self.spark.read.table(baseline_table)
                .collect()
            )
            return {r["col_name"]: {"type": r["col_type"], "nullable": r["nullable"]} for r in rows}
        except Exception as e:
            logger.warning("Could not load baseline from %s: %s", baseline_table, e)
            return {}

    def compare(
        self,
        table_name: str,
        baseline: dict[str, dict],
    ) -> DriftReport:
        """Compare live schema against baseline and return a DriftReport."""
        live = self.get_live_schema(table_name)
        report = DriftReport(table=table_name)

        live_cols  = set(live.keys())
        base_cols  = set(baseline.keys())

        report.added_columns   = sorted(live_cols - base_cols)
        report.removed_columns = sorted(base_cols - live_cols)

        for col in live_cols & base_cols:
            if live[col]["type"] != baseline[col]["type"]:
                report.type_changes.append({
                    "column": col,
                    "before": baseline[col]["type"],
                    "after": live[col]["type"],
                })
            if live[col]["nullable"] != baseline[col]["nullable"]:
                report.nullable_changes.append({
                    "column": col,
                    "before": baseline[col]["nullable"],
                    "after": live[col]["nullable"],
                })

        report.has_drift = bool(
            report.added_columns
            or report.removed_columns
            or report.type_changes
            or report.nullable_changes
        )

        # Log to MLflow
        mlflow.log_metric(f"{table_name}.schema_drift", int(report.has_drift))
        mlflow.log_metric(f"{table_name}.added_cols",   len(report.added_columns))
        mlflow.log_metric(f"{table_name}.removed_cols", len(report.removed_columns))
        mlflow.log_metric(f"{table_name}.type_changes", len(report.type_changes))

        if report.has_drift:
            logger.warning(report.summary())
        else:
            logger.info(report.summary())

        return report

    def run(self, table_name: str, baseline_table: str) -> DriftReport:
        """Convenience method: load baseline then compare."""
        baseline = self.load_baseline(baseline_table)
        if not baseline:
            logger.warning("Empty baseline for %s — skipping drift check", table_name)
            return DriftReport(table=table_name)
        return self.compare(table_name, baseline)
