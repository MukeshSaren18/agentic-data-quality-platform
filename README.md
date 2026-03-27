# Agentic Data Quality & Self-Healing Pipeline Platform

![Databricks](https://img.shields.io/badge/Databricks-Delta_Live_Tables-red)
![LangChain](https://img.shields.io/badge/LangChain-0.2-green)
![MLflow](https://img.shields.io/badge/MLflow-tracking-blue)
![PySpark](https://img.shields.io/badge/PySpark-3.5-orange)
![License](https://img.shields.io/badge/license-MIT-lightgrey)

An end-to-end **LLM-powered data quality and observability platform** built on Azure Databricks. Autonomous LangChain agents detect schema drift, statistical anomalies, and SLA breaches across the Medallion Architecture — then trigger automated remediation, quarantine bad records, and log all findings to MLflow. Reduced data anomalies by **35%** and manual monitoring to **zero**.

---

## Architecture

```
Raw Data Sources
      │
      ▼
┌─────────────────────────────────────────────────┐
│              BRONZE LAYER (DLT)                  │
│  Auto Loader ingestion → Schema validation       │
│  → Quarantine sink for schema violations         │
└──────────────────────┬──────────────────────────┘
                       │ Clean records
                       ▼
┌─────────────────────────────────────────────────┐
│              SILVER LAYER (DLT)                  │
│  Transformations → Statistical anomaly checks    │
│  → LLM Anomaly Detector Agent                   │
└──────────────────────┬──────────────────────────┘
                       │
                       ▼
┌─────────────────────────────────────────────────┐
│               GOLD LAYER (DLT)                   │
│  Aggregations → SLA Monitor Agent               │
│  → MLflow logging → Auto-remediation triggers   │
└─────────────────────────────────────────────────┘

        ┌──────────────────────────┐
        │   LangChain Agent Layer  │
        │  ┌─────────────────────┐ │
        │  │ Schema Drift Agent  │ │
        │  │ Anomaly Detector    │ │
        │  │ SLA Monitor         │ │
        │  │ Remediation Agent   │ │
        │  └─────────────────────┘ │
        │     MLflow Tracking       │
        └──────────────────────────┘
```

---

## Key Features

- **LLM-based anomaly detection** — agents explain *why* a record is anomalous, not just flag it
- **Schema drift monitoring** — compares live schema against Unity Catalog baseline, alerts on changes
- **SLA breach detection** — monitors pipeline completion times against defined SLAs
- **Self-healing remediation** — bad records quarantined automatically; pipelines retried with adjusted parameters
- **MLflow integration** — all agent findings, metrics, and model performance logged for auditability
- **Delta Live Tables** — declarative Bronze/Silver/Gold pipeline with built-in lineage

---

## Project Structure

```
agentic-data-quality-platform/
├── src/
│   ├── agents/
│   │   ├── anomaly_detector.py      # LLM-powered statistical anomaly agent
│   │   ├── schema_drift_monitor.py  # Schema comparison & drift detection
│   │   ├── sla_monitor.py           # SLA breach detection & alerting
│   │   └── remediation_agent.py     # Auto-remediation orchestrator
│   ├── pipelines/
│   │   ├── bronze_dlt.py            # DLT Bronze layer definitions
│   │   ├── silver_dlt.py            # DLT Silver layer + quality gates
│   │   └── gold_dlt.py              # DLT Gold layer + SLA checks
│   └── monitoring/
│       └── mlflow_logger.py         # Centralised MLflow logging utilities
├── tests/
├── .github/workflows/ci.yml
└── requirements.txt
```

---

## Quickstart (Databricks)

1. Upload `src/` to your Databricks workspace or link via Git integration
2. Create a DLT pipeline pointing to `src/pipelines/bronze_dlt.py`
3. Set the following Databricks secrets:
   ```
   OPENAI_API_KEY       — LLM agent calls
   MLFLOW_TRACKING_URI  — MLflow server URI
   ALERT_WEBHOOK_URL    — Slack/Teams webhook for breach alerts
   ```
4. Run the DLT pipeline — agents activate automatically on each batch

---

## Results

| Metric | Before | After |
|--------|--------|-------|
| Data anomaly rate | baseline | **-35%** |
| Manual monitoring hours/week | ~8 hrs | **0** |
| Mean time to detect quality issue | ~4 hours | **< 5 minutes** |
| Schema drift incidents caught | manual | **100% automated** |

---

## Tech Stack

`Python 3.11` · `PySpark 3.5` · `Delta Live Tables` · `LangChain` · `MLflow` · `Azure Databricks` · `Unity Catalog` · `Auto Loader`
