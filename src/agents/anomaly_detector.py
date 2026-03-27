import logging
from dataclasses import dataclass
from typing import Optional
import mlflow
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import JsonOutputParser
from pyspark.sql import DataFrame
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)

ANOMALY_PROMPT = ChatPromptTemplate.from_messages([
    ("system", """You are a data quality expert. Analyse the statistical profile of a dataset column
and determine whether anomalies are present.

Return a JSON object with:
- "is_anomalous": true/false
- "severity": "low" | "medium" | "high" | "none"
- "reason": concise explanation (max 2 sentences)
- "recommended_action": "quarantine" | "flag" | "pass" | "investigate"

Return ONLY valid JSON, no markdown."""),
    ("human", """Column: {column_name}
Data Type: {data_type}
Stats:
  - null_rate: {null_rate:.4f}
  - distinct_count: {distinct_count}
  - mean: {mean}
  - stddev: {stddev}
  - min: {min_val}
  - max: {max_val}
  - p25: {p25}
  - p75: {p75}

Baseline null_rate: {baseline_null_rate:.4f}
Baseline mean: {baseline_mean}
Baseline stddev: {baseline_stddev}

Assess whether this column profile indicates an anomaly."""),
])


@dataclass
class AnomalyResult:
    column: str
    is_anomalous: bool
    severity: str
    reason: str
    recommended_action: str


class AnomalyDetectorAgent:
    """
    LLM-powered anomaly detector. Computes per-column statistics from a
    PySpark DataFrame and invokes an LLM to assess whether each column
    has drifted from its baseline profile.
    """

    def __init__(self, openai_api_key: str, model: str = "gpt-4o"):
        self.llm = ChatOpenAI(model=model, temperature=0, openai_api_key=openai_api_key)
        self.chain = ANOMALY_PROMPT | self.llm | JsonOutputParser()

    def _compute_stats(self, df: DataFrame, column: str) -> dict:
        """Compute descriptive statistics for a single column."""
        stats = (
            df.select(
                F.count(F.when(F.col(column).isNull(), 1)).alias("null_count"),
                F.count("*").alias("total"),
                F.countDistinct(column).alias("distinct_count"),
                F.mean(column).cast("double").alias("mean"),
                F.stddev(column).cast("double").alias("stddev"),
                F.min(column).cast("string").alias("min_val"),
                F.max(column).cast("string").alias("max_val"),
            )
            .collect()[0]
            .asDict()
        )
        total = stats["total"] or 1
        stats["null_rate"] = stats["null_count"] / total

        # Approx percentiles for numeric columns
        try:
            p = df.approxQuantile(column, [0.25, 0.75], 0.01)
            stats["p25"] = p[0] if p else None
            stats["p75"] = p[1] if p else None
        except Exception:
            stats["p25"] = None
            stats["p75"] = None

        return stats

    def detect(
        self,
        df: DataFrame,
        baseline: Optional[dict] = None,
        table_name: str = "unknown",
    ) -> list[AnomalyResult]:
        """
        Run anomaly detection across all numeric columns.
        Logs results to the active MLflow run.
        """
        numeric_cols = [
            f.name for f in df.schema.fields
            if str(f.dataType) in ("DoubleType", "FloatType", "LongType", "IntegerType")
        ]

        results = []
        baseline = baseline or {}

        for col in numeric_cols:
            stats = self._compute_stats(df, col)
            col_baseline = baseline.get(col, {})

            try:
                raw = self.chain.invoke({
                    "column_name": col,
                    "data_type": str(df.schema[col].dataType),
                    "null_rate": stats["null_rate"],
                    "distinct_count": stats["distinct_count"],
                    "mean": stats.get("mean") or "N/A",
                    "stddev": stats.get("stddev") or "N/A",
                    "min_val": stats.get("min_val") or "N/A",
                    "max_val": stats.get("max_val") or "N/A",
                    "p25": stats.get("p25") or "N/A",
                    "p75": stats.get("p75") or "N/A",
                    "baseline_null_rate": col_baseline.get("null_rate", 0.0),
                    "baseline_mean": col_baseline.get("mean", "N/A"),
                    "baseline_stddev": col_baseline.get("stddev", "N/A"),
                })
                result = AnomalyResult(
                    column=col,
                    is_anomalous=raw["is_anomalous"],
                    severity=raw["severity"],
                    reason=raw["reason"],
                    recommended_action=raw["recommended_action"],
                )
            except Exception as e:
                logger.warning("LLM call failed for column %s: %s — defaulting to pass", col, e)
                result = AnomalyResult(
                    column=col, is_anomalous=False,
                    severity="none", reason="LLM unavailable",
                    recommended_action="pass",
                )

            results.append(result)
            mlflow.log_metric(f"{table_name}.{col}.null_rate", stats["null_rate"])
            mlflow.log_metric(f"{table_name}.{col}.anomaly", int(result.is_anomalous))
            if result.is_anomalous:
                logger.warning(
                    "ANOMALY [%s] column=%s severity=%s action=%s | %s",
                    table_name, col, result.severity, result.recommended_action, result.reason,
                )

        return results
