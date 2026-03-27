"""
Unit tests for Agentic Data Quality Platform
Run with: pytest tests/ -v
"""
import pytest
from unittest.mock import MagicMock, patch, AsyncMock
from dataclasses import dataclass


# ── Anomaly Detector ──────────────────────────────────────────────────────────

class TestAnomalyDetectorAgent:
    def _make_mock_df(self, rows):
        """Create a minimal mock PySpark DataFrame."""
        from pyspark.sql.types import StructType, StructField, DoubleType
        schema = StructType([StructField("amount", DoubleType())])
        mock_df = MagicMock()
        mock_df.schema.fields = [MagicMock(name="amount", dataType=DoubleType())]
        mock_df.schema.__getitem__ = lambda self, k: MagicMock(dataType=DoubleType())

        stat_row = MagicMock()
        stat_row.asDict.return_value = {
            "null_count": 5, "total": 100, "distinct_count": 80,
            "mean": 42.0, "stddev": 8.5, "min_val": "1.0", "max_val": "200.0",
        }
        mock_df.select.return_value.collect.return_value = [stat_row]
        mock_df.approxQuantile.return_value = [20.0, 65.0]
        mock_df.filter.return_value.count.return_value = 5
        return mock_df

    def test_detect_flags_anomalous_column(self):
        from src.agents.anomaly_detector import AnomalyDetectorAgent

        agent = AnomalyDetectorAgent(openai_api_key="test-key")
        mock_df = self._make_mock_df([])

        llm_response = {
            "is_anomalous": True,
            "severity": "high",
            "reason": "Null rate 0.05 is 5x the baseline of 0.01.",
            "recommended_action": "quarantine",
        }

        with patch.object(agent, "chain") as mock_chain:
            mock_chain.invoke = MagicMock(return_value=llm_response)
            with patch("mlflow.log_metric"):
                results = agent.detect(mock_df, baseline={"amount": {"null_rate": 0.01, "mean": 40.0, "stddev": 7.0}})

        assert len(results) == 1
        assert results[0].is_anomalous is True
        assert results[0].severity == "high"
        assert results[0].recommended_action == "quarantine"

    def test_detect_passes_clean_column(self):
        from src.agents.anomaly_detector import AnomalyDetectorAgent

        agent = AnomalyDetectorAgent(openai_api_key="test-key")
        mock_df = self._make_mock_df([])

        llm_response = {
            "is_anomalous": False,
            "severity": "none",
            "reason": "Column stats are within expected range.",
            "recommended_action": "pass",
        }

        with patch.object(agent, "chain") as mock_chain:
            mock_chain.invoke = MagicMock(return_value=llm_response)
            with patch("mlflow.log_metric"):
                results = agent.detect(mock_df)

        assert results[0].is_anomalous is False
        assert results[0].recommended_action == "pass"


# ── Schema Drift Monitor ──────────────────────────────────────────────────────

class TestSchemaDriftMonitor:
    def _make_monitor(self):
        from src.agents.schema_drift_monitor import SchemaDriftMonitor
        spark = MagicMock()
        return SchemaDriftMonitor(spark=spark)

    def test_detects_added_column(self):
        monitor = self._make_monitor()
        baseline = {
            "order_id":     {"type": "StringType()", "nullable": False},
            "amount":       {"type": "DoubleType()", "nullable": True},
        }
        live = {
            "order_id":     {"type": "StringType()", "nullable": False},
            "amount":       {"type": "DoubleType()", "nullable": True},
            "new_column":   {"type": "StringType()", "nullable": True},  # added
        }
        monitor.get_live_schema = MagicMock(return_value=live)
        with patch("mlflow.log_metric"):
            report = monitor.compare("test_table", baseline)

        assert report.has_drift is True
        assert "new_column" in report.added_columns

    def test_detects_type_change(self):
        monitor = self._make_monitor()
        baseline = {"amount": {"type": "DoubleType()", "nullable": True}}
        live     = {"amount": {"type": "StringType()", "nullable": True}}  # type changed

        monitor.get_live_schema = MagicMock(return_value=live)
        with patch("mlflow.log_metric"):
            report = monitor.compare("test_table", baseline)

        assert report.has_drift is True
        assert len(report.type_changes) == 1
        assert report.type_changes[0]["column"] == "amount"

    def test_no_drift_returns_clean_report(self):
        monitor = self._make_monitor()
        schema = {"order_id": {"type": "StringType()", "nullable": False}}
        monitor.get_live_schema = MagicMock(return_value=schema)
        with patch("mlflow.log_metric"):
            report = monitor.compare("test_table", schema)

        assert report.has_drift is False


# ── SLA Monitor ───────────────────────────────────────────────────────────────

class TestSLAMonitorAgent:
    def _make_monitor(self):
        from src.agents.sla_monitor import SLAMonitorAgent
        spark = MagicMock()
        return SLAMonitorAgent(spark=spark, alert_webhook_url=None)

    def test_duration_breach_detected(self):
        from src.agents.sla_monitor import SLADefinition
        monitor = self._make_monitor()
        sla = SLADefinition(pipeline_name="test_pipe", max_duration_minutes=10)
        result = monitor.check_duration(sla, elapsed_minutes=15.5)
        assert result.breached is True
        assert result.breach_type == "duration"
        assert result.actual_value == 15.5

    def test_duration_sla_met(self):
        from src.agents.sla_monitor import SLADefinition
        monitor = self._make_monitor()
        sla = SLADefinition(pipeline_name="test_pipe", max_duration_minutes=10)
        result = monitor.check_duration(sla, elapsed_minutes=7.2)
        assert result.breached is False
        assert result.breach_type is None


# ── Remediation Agent ─────────────────────────────────────────────────────────

class TestRemediationAgent:
    def _make_agent(self):
        from src.agents.remediation_agent import RemediationAgent
        spark = MagicMock()
        return RemediationAgent(spark=spark)

    def test_quarantine_writes_bad_rows(self):
        from src.agents.remediation_agent import RemediationAction
        agent = self._make_agent()

        mock_df   = MagicMock()
        bad_df    = MagicMock()
        good_df   = MagicMock()
        bad_df.count.return_value = 12
        mock_df.filter.side_effect = [bad_df, good_df]
        bad_df.withColumn.return_value = bad_df
        bad_df.write.format.return_value.mode.return_value.option.return_value.saveAsTable = MagicMock()

        with patch("mlflow.log_metric"):
            result = agent.quarantine(
                mock_df,
                bad_row_filter=MagicMock(),
                table_name="silver_orders",
                reason="null amount",
            )

        assert result.action == RemediationAction.QUARANTINE
        assert result.affected_rows == 12
        assert "silver_orders" in result.quarantine_table
