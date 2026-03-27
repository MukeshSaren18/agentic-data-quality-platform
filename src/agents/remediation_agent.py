import logging
from enum import Enum
from dataclasses import dataclass
from typing import Optional
import mlflow
from pyspark.sql import DataFrame, SparkSession
from pyspark.sql import functions as F

logger = logging.getLogger(__name__)


class RemediationAction(str, Enum):
    QUARANTINE   = "quarantine"
    FLAG         = "flag"
    DROP         = "drop"
    IMPUTE_MEAN  = "impute_mean"
    IMPUTE_NULL  = "impute_null"
    PASS         = "pass"


@dataclass
class RemediationResult:
    table: str
    action: RemediationAction
    affected_rows: int
    quarantine_table: Optional[str]
    message: str


class RemediationAgent:
    """
    Executes automated remediation actions on DataFrames based on
    anomaly detection and schema drift findings.

    Supported actions:
    - QUARANTINE  : write bad rows to a quarantine Delta table
    - FLAG        : add a __dq_flag column marking bad rows for downstream review
    - DROP        : remove bad rows from the dataset
    - IMPUTE_MEAN : replace nulls in a column with the column mean
    - IMPUTE_NULL : replace a sentinel value with NULL
    - PASS        : no action, log only
    """

    def __init__(self, spark: SparkSession, quarantine_base_path: str = "main.dq.quarantine"):
        self.spark = spark
        self.quarantine_base = quarantine_base_path

    def quarantine(
        self,
        df: DataFrame,
        bad_row_filter,
        table_name: str,
        reason: str,
    ) -> RemediationResult:
        """Write rows matching bad_row_filter to a quarantine table; return clean df."""
        bad_df  = df.filter(bad_row_filter).withColumn("__dq_reason", F.lit(reason))
        good_df = df.filter(~bad_row_filter)

        bad_count = bad_df.count()
        qtable = f"{self.quarantine_base}_{table_name.replace('.', '_')}"

        (
            bad_df.write
            .format("delta")
            .mode("append")
            .option("mergeSchema", "true")
            .saveAsTable(qtable)
        )

        mlflow.log_metric(f"{table_name}.quarantined_rows", bad_count)
        logger.warning("Quarantined %d rows from %s → %s | Reason: %s", bad_count, table_name, qtable, reason)

        return RemediationResult(
            table=table_name,
            action=RemediationAction.QUARANTINE,
            affected_rows=bad_count,
            quarantine_table=qtable,
            message=f"Quarantined {bad_count:,} rows. Reason: {reason}",
        )

    def flag(self, df: DataFrame, bad_row_filter, flag_col: str = "__dq_flag") -> DataFrame:
        """Add a boolean flag column to the DataFrame without removing rows."""
        return df.withColumn(flag_col, bad_row_filter)

    def drop_bad_rows(self, df: DataFrame, bad_row_filter, table_name: str) -> tuple[DataFrame, RemediationResult]:
        clean_df  = df.filter(~bad_row_filter)
        dropped   = df.count() - clean_df.count()
        mlflow.log_metric(f"{table_name}.dropped_rows", dropped)
        logger.info("Dropped %d bad rows from %s", dropped, table_name)
        return clean_df, RemediationResult(
            table=table_name, action=RemediationAction.DROP,
            affected_rows=dropped, quarantine_table=None,
            message=f"Dropped {dropped:,} rows.",
        )

    def impute_mean(self, df: DataFrame, column: str, table_name: str) -> tuple[DataFrame, RemediationResult]:
        mean_val = df.agg(F.mean(column)).collect()[0][0]
        imputed_df = df.fillna({column: mean_val})
        null_count = df.filter(F.col(column).isNull()).count()
        mlflow.log_metric(f"{table_name}.{column}.imputed_nulls", null_count)
        logger.info("Imputed %d nulls in %s.%s with mean=%.4f", null_count, table_name, column, mean_val)
        return imputed_df, RemediationResult(
            table=table_name, action=RemediationAction.IMPUTE_MEAN,
            affected_rows=null_count, quarantine_table=None,
            message=f"Imputed {null_count:,} nulls in '{column}' with mean={mean_val:.4f}",
        )

    def run_from_anomaly_results(
        self,
        df: DataFrame,
        anomaly_results: list,
        table_name: str,
    ) -> tuple[DataFrame, list[RemediationResult]]:
        """
        Automatically select and apply remediation based on AnomalyResult recommendations.
        Returns the cleaned DataFrame and a list of RemediationResults.
        """
        remediation_log = []
        clean_df = df

        for ar in anomaly_results:
            if not ar.is_anomalous:
                continue

            if ar.recommended_action == RemediationAction.QUARANTINE:
                result = self.quarantine(
                    clean_df,
                    bad_row_filter=F.col(ar.column).isNull(),
                    table_name=table_name,
                    reason=ar.reason,
                )
                clean_df = clean_df.filter(F.col(ar.column).isNotNull())
                remediation_log.append(result)

            elif ar.recommended_action == RemediationAction.FLAG:
                clean_df = self.flag(clean_df, F.col(ar.column).isNull())
                remediation_log.append(RemediationResult(
                    table=table_name, action=RemediationAction.FLAG,
                    affected_rows=0, quarantine_table=None,
                    message=f"Flagged rows with null '{ar.column}'",
                ))

            elif ar.recommended_action == RemediationAction.IMPUTE_MEAN:
                try:
                    clean_df, result = self.impute_mean(clean_df, ar.column, table_name)
                    remediation_log.append(result)
                except Exception as e:
                    logger.warning("Imputation failed for %s: %s", ar.column, e)

        return clean_df, remediation_log
