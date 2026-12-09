# TRUSTGRAPH AI — Enterprise Fraud Intelligence & Risk Decision Platform

> **Detect Earlier. Investigate Smarter. Protect Every Transaction.**

TRUSTGRAPH AI is a modular enterprise financial crime intelligence, graph analytics, and explainable risk decision platform supporting three independently configurable verticals:

1. **Banking & Financial Crime Intelligence** (UPI/IMPS/NEFT/RTGS fraud, money-mule fan-in/fan-out, circular layering, dormant reactivation, velocity monitoring)
2. **Insurance Claims Intelligence** (duplicate document hashes, suspiciously early claims, shared payout account clusters, provider-agent collusion)
3. **Lending & NBFC Risk Intelligence** (repeated applications, identity-to-bank mismatches, document reuse, introducer rings — strictly free of protected personal attributes)

---

## Architecture Highlights

```mermaid
flowchart LR
    Events["REST / CSV / Kafka Stream"] --> Val["Schema Validation & DLQ"]
    Val --> Feat["Causal Feature Engineering"]
    Feat --> ML["Calibrated LightGBM + XGBoost + Isolation Forest + SHAP"]
    Feat --> Graph["Entity Graph Engine (Neo4j / NetworkX)"]
    ML --> Fusion["Risk Fusion & Configurable Bands"]
    Graph --> Fusion
    Fusion --> Cases["Case Management & Audit Trail"]
    Cases --> Copilot["LangGraph Copilot + FAISS Regulatory RAG"]
    Cases --> Web["Next.js 15 Enterprise Console"]
```

## Quick Start (Local Development)

### 1. Python Backend & ML Setup
```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m scripts.train_all
.\.venv\Scripts\python.exe -m scripts.generate_evaluation_report
.\.venv\Scripts\python.exe -m scripts.seed_all
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
```

### 2. Next.js Frontend Setup
```powershell
cd apps\web
npm install
npm run dev
```

Open `http://localhost:3000` and sign in with any of the seeded RBAC demo roles (e.g., `investigator@trustgraph.ai` / `TrustGraph@Investigator1`).

### 3. Docker Compose (Full Stack with Postgres, Redis, Redpanda, Neo4j, Prometheus, Grafana)
```bash
docker compose up -d --build
```

### 4. Running Benchmarks, Leakage Audit & Test Suite
```powershell
.\.venv\Scripts\python.exe -m scripts.run_leakage_audit
.\.venv\Scripts\python.exe -m scripts.validate_datasets
.\.venv\Scripts\python.exe -m ml.evaluation.provenance
.\.venv\Scripts\python.exe -m scripts.run_readiness_benchmarks
.\.venv\Scripts\python.exe -m pytest -v
```

> **Readiness Classification:** Portfolio-Ready / Controlled Pilot Demonstrator (**54/54 `pytest` passing + Next.js 15 production build verified**). Runs strictly on synthetic and research datasets. See [Master Completion Report](reports/TRUSTGRAPH_AI_MASTER_COMPLETION_REPORT.md) and [Production Readiness Assessment](reports/PRODUCTION_READINESS_ASSESSMENT.md) for deployment status and institutional prerequisites.

## Documentation & Portfolio Index
- [Master Completion Report](reports/TRUSTGRAPH_AI_MASTER_COMPLETION_REPORT.md)
- [Master Project Audit](reports/MASTER_PROJECT_AUDIT.md)
- [Cloud & Portfolio Deployment Guide](docs/CLOUD_DEPLOYMENT_GUIDE.md)
- [LinkedIn Launch Post Draft](portfolio/LINKEDIN_LAUNCH_POST.md) · [Demo Walkthrough](portfolio/DEMO_WALKTHROUGH.md) · [Screenshots Checklist](portfolio/PROJECT_SCREENSHOTS_CHECKLIST.md)
- [Phase 1B Final Summary](reports/PHASE_1B_FINAL_SUMMARY.md) · [Phase 1C Final Summary](reports/PHASE_1C_FINAL_SUMMARY.md)
- [Final Executive Project Report](reports/FINAL_EXECUTIVE_PROJECT_REPORT.md)
- [Production Readiness Assessment](reports/PRODUCTION_READINESS_ASSESSMENT.md)
- [Security & Privacy Audit](reports/SECURITY_AND_PRIVACY_AUDIT.md)
- [End-to-End Test Report](reports/END_TO_END_TEST_REPORT.md)
- [Performance & Load Test Report](reports/PERFORMANCE_AND_LOAD_TEST_REPORT.md)
- [Deployment Verification Report](reports/DEPLOYMENT_VERIFICATION_REPORT.md)
- [MLOps Readiness Report](reports/MLOPS_READINESS_REPORT.md)
- [Architecture](docs/ARCHITECTURE.md)
- [API Documentation](docs/API_DOCUMENTATION.md)
- [Installation & Deployment Guide](docs/INSTALLATION_AND_DEPLOYMENT.md)
- [Initial Repository Audit](docs/INITIAL_REPOSITORY_AUDIT.md)
- [Development Progress & Audit](docs/DEVELOPMENT_PROGRESS.md)
- [Data Provenance](docs/DATA_PROVENANCE.md)
- [Data Licenses](docs/DATA_LICENSES.md)
- [Data Leakage Audit](docs/DATA_LEAKAGE_AUDIT.md)
- [Product Requirements](docs/PRODUCT_REQUIREMENTS.md)
- [Banking Use Cases](docs/BANKING_USE_CASES.md)
- [Insurance Use Cases](docs/INSURANCE_USE_CASES.md)
- [Data Dictionary](docs/DATA_DICTIONARY.md)
- [API Reference](docs/API_REFERENCE.md)
- [Model Card](docs/MODEL_CARD.md)
- [Data Card](docs/DATA_CARD.md)
- [ML Evaluation Report (Measured)](docs/ML_EVALUATION.md)
- [Graph Schema](docs/GRAPH_SCHEMA.md)
- [Security Architecture](docs/SECURITY.md)
- [Threat Model](docs/THREAT_MODEL.md)
- [AI Governance](docs/AI_GOVERNANCE.md)
- [Deployment Guide](docs/DEPLOYMENT.md)
- [Operations Runbook](docs/OPERATIONS_RUNBOOK.md)
- [Testing Guide](docs/TESTING.md)
