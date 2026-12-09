# Initial Repository Audit — TRUSTGRAPH AI

**Audit Date:** 2026-12-09  
**Git Checkpoint:** `2e78050` (`main` synced with `origin/main`, plus untracked `scripts/generate_pdf_report.py` and `docs/TRUSTGRAPH_AI_Evaluation_Report.pdf`)  
**Repository:** https://github.com/sachinsadhish466-arch/trustgraph-ai

---

## 1. Existing Architecture & Structure

TRUSTGRAPH AI is organized as a modular monorepo:
- **`apps/web/`**: Next.js `15.5.29` + React 19 + TypeScript + Tailwind CSS frontend with 22 App Router routes, dark/light themes, SVG Graph Explorer, and calibration/comparison charts.
- **`backend/`**: FastAPI `0.165.1` application with versioned `/api/v1` REST routers, SQLAlchemy `2.1.9` ORM, Alembic `1.20.1` migrations, JWT (`PyJWT`) + Argon2id (`argon2-cffi`) auth, 6-role RBAC, tenant-scoped queries, sliding-window rate limiter, structured JSON PII-masked logging, and LangGraph `1.2.25` investigation copilot.
- **`ml/`**: Domain packages (`banking/`, `insurance/`, `lending/`), causal feature engineering (`features/`), training/calibration (`training/`), metrics/promotion gates (`evaluation/`), SHAP inference (`inference/`), and rule engine (`rules.py`).
- **`graph/`**: Dual-backend `GraphIntelligenceStore` (NetworkX `3.7` + Neo4j `6.4.1` Cypher mirror), PageRank, betweenness centrality, greedy modularity communities, and Node2Vec random-walk SVD embeddings (`graph/algorithms/analytics.py`).
- **`rag/`**: FAISS (`faiss-cpu 1.16.0`) vector index (`VectorStoreAdapter`) over 6 curated RBI, FIU-IND, IRDAI, and internal governance policy passages.
- **`streaming/`**: Async event pipeline (`pipeline.py`), schemas, producers, and standalone `aiokafka 0.15.0` consumer worker (`consumers/worker.py`) with idempotency, retries, and Dead-Letter Queue (`DeadLetterEvent`).
- **`database/`**: Alembic migration `0001_initial_schema.py` and deterministic synthetic generators/seeders (`database/seed/`).
- **`monitoring/`**: Evidently `0.7.23` + KS-test drift monitor (`drift.py`), Prometheus `/metrics`, OpenTelemetry SDK hooks, and Grafana provisioning.
- **`infra/` & `.github/workflows/`**: Dockerfiles, `docker-compose.yml` (8 services), Prometheus & Grafana configs, and GitHub Actions CI.

---

## 2. Existing Technologies & Dependencies

- **Local Python**: `3.14.10` (`.venv`), **Docker Backend**: `python:3.12-slim`, **Node.js**: `v26.13.0` (`npm 11.20.0`).
- **Core Python Packages (`requirements.txt`)**: `fastapi`, `uvicorn`, `sqlalchemy`, `alembic`, `psycopg[binary]`, `aiosqlite`, `lightgbm`, `xgboost`, `scikit-learn`, `shap`, `mlflow`, `evidently`, `networkx`, `neo4j`, `langgraph`, `langchain-core`, `faiss-cpu`, `redis`, `aiokafka`, `prometheus-client`, `opentelemetry-api`, `opentelemetry-sdk`, `pyarrow`, `pytest`.
- **Missing / Newly Needed Dependencies**: `datasets` (Hugging Face), `pandera` (data quality validation), `kaggle` (Kaggle CLI).
- **Unavailable Locally**: `java` / `mvn` (not installed on host; impacts native Java execution of IBM AMLSim / PySpark JVM locally unless run via Python scripts or Docker). `torch` / `torch_geometric` are not installed.

---

## 3. Completed vs. Incomplete Functionality

### Completed Functionality
- End-to-end Banking, Insurance, and Lending REST scoring APIs with automated Investigation Case creation, notes, assignment, human review disposition, and append-only `AuditLog`.
- Security controls: 6-role RBAC, tenant isolation, raw PAN/card rejection, log PII masking, rate limiting, and Next.js `15.5.29` security patch.
- Graph intelligence: NetworkX + Neo4j dual-write, neighborhood traversals (`/accounts/{id}/network`, `/claims/{id}/network`), mule hubs, 3-hop cycles, PageRank, betweenness, communities, and Node2Vec peer similarity.
- LangGraph read-only investigation copilot + FAISS regulatory RAG + human approval gates.
- 16 automated `pytest` tests passing, Next.js build passing across 22 routes, and 8 Docker Compose services running cleanly.

### Incomplete Functionality & Gaps Relative to Upgraded Specification
1. **External Research Datasets**: Only internal synthetic data (`database/seed/generators.py`) is currently used; zero independently sourced public datasets (`IBM AMLSim`, `IBM AML-Data`, `PaySim`, `ULB Credit Card`, `IEEE-CIS`, `GNOTHEIA`, `Insurance Generator`, `FreeInsuranceClaims100M`, `Home Credit`) are integrated or manifested.
2. **Dataset Download & Provenance Infrastructure**: `scripts/download_datasets.py`, `scripts/validate_datasets.py`, `scripts/build_dataset_manifest.py`, `scripts/inspect_dataset_schemas.py`, `data/manifests/datasets.json`, `docs/DATA_PROVENANCE.md`, and `docs/DATA_LICENSES.md` do not exist yet.
3. **Data Quality Framework**: No Pandera/Great Expectations schema contracts or automated `reports/data_quality/` artifacts covering foreign-key integrity, entity consistency, and external dataset validation.
4. **Lending Credit Default vs. Application Fraud Separation**: Lending currently only models synthetic `lending_anomaly`; an independent **credit default prediction** task (`Home Credit Default Risk` or structured repayment task) does not yet exist.
5. **Generalization Testing (Entity & Network Holdouts)**: Models have only been evaluated on single-seed chronological splits (`v1.0.0`) where entities and fraud networks overlap between train and test.

---

## 4. Current Model Evaluation Methodology & Data Leakage Risks

Inspecting `database/seed/generators.py`, `ml/features/`, and `ml/training/trainer.py` revealed **critical entity/network overlap and synthetic shortcut risks** that explain why measured accuracies were `98.60%–99.60%`:

1. **Fraud-Ring Entity Reuse Across Chronological Splits (HIGH)**:
   - In `generate_banking_dataset`, `mule_accounts = accounts[480:515]`, `ring_devices = devices[340:355]`, and `ring_ips = ips[210:225]` are reused across all 60 days (train, validation, and test) and are *disproportionately* touched by fraud rows.
   - `compute_banking_features_batch` accumulates `receiver_senders`, `device_accts`, and `ip_accts` across the full 60-day timeline. Consequently, test-set fraud rows targeting those same mule accounts/devices inherit large degree counts accumulated during the training window.
2. **Insurance & Lending Ring Overlap Across Splits (HIGH)**:
   - `collusive_providers`, `collusive_agents`, `shared_pay_accts`, `duplicate_pool_hashes` (Insurance) and `risky_introducers`, `shared_devices`, `shared_banks`, `reused_docs` (Lending) span train, validation, and test windows.
3. **Lack of Unseen-Entity / Unseen-Network Holdout Evaluation (HIGH)**:
   - Without an entity-disjoint and network-disjoint holdout split, the model's ability to generalize to *brand-new* fraud rings and unseen accounts is untested.
4. **IsolationForest Normalization Fit Scope (LOW)**:
   - In `ml/training/trainer.py`, `iso_min` and `iso_max` (`np.percentile(..., 2/98)`) were computed on `X_val_sc` rather than strictly on `X_train_sc`.
5. **No External Benchmark Validation (HIGH)**:
   - No independent public dataset (e.g., ULB Credit Card, PaySim, IBM AMLSim, GNOTHEIA) has been tested as an out-of-distribution or independent benchmark.

---

## 5. Security, Performance & Dependency Gaps

- **Security**:
  - `.env.example` contains dev placeholder `JWT_SECRET_KEY`; runtime should warn/reject weak default secrets when `APP_ENV=production`.
  - No Kaggle credential handling yet (must enforce env/file-only lookup, never commit or log `~/.kaggle/kaggle.json`).
  - `npm audit --omit=dev` still reports 1 high (`postcss` / `sharp` transitive) and 1 moderate advisory (`next 15.5.29` has 0 critical advisories).
- **Performance**:
  - Real-time scoring uses per-request synchronous SQL queries for sender/receiver history; for very large datasets (e.g., 100k+ rows), batch/vectorized feature pipelines and SQLite/Postgres indexing benchmarks are needed.
- **Dependencies & Environment**:
  - Kaggle CLI lacks `~/.kaggle/kaggle.json` on this host, and competition datasets (`ieee-fraud-detection`, `home-credit-default-risk`) require explicit user competition rule acceptance.
  - `java`/`mvn` are absent locally, so IBM AMLSim Java simulation cannot execute natively without Docker/JDK—requiring either AMLSim's Python generator scripts or a Dockerized Java/Python runner, and PySpark falls back to Pandas locally.

---

## 6. Recommended Implementation Roadmap

1. **Checkpoint & Data Layout**: Preserve checkpoint (`2e78050`), create `data/{raw,interim,processed,external_test,synthetic,samples,manifests}` and `reports/{data_quality,leakage_audit}`.
2. **Dataset Download & Validation Manager**: Build `scripts/download_datasets.py`, `scripts/validate_datasets.py`, `scripts/build_dataset_manifest.py`, `scripts/inspect_dataset_schemas.py`, `data/manifests/datasets.json`, `docs/DATA_PROVENANCE.md`, and `docs/DATA_LICENSES.md`. Acquire all publicly accessible, license-cleared sources (GitHub `IBM/AMLSim`, `MobeenFatimaa/Insurance-Claim-Fraud-Detection-Dataset-Generator`, Hugging Face `GNOTHEIA` v1/v2, and small sample metadata inspection of `FreeInsuranceClaims100M`), while cleanly reporting any Kaggle credential/competition-rule blockers.
3. **Pandera Data Quality Pipeline**: Implement schema, FK, duplicate, outlier, and class-balance validators generating `reports/data_quality/*.json` & `.md`.
4. **Formal Data Leakage Audit & Remediation (`docs/DATA_LEAKAGE_AUDIT.md`)**: Fix training-only normalization (`iso_min`/`iso_max`), build **strictly entity-disjoint & network-disjoint** splits (`unseen_entity` & `unseen_network` holdouts) alongside chronological splits, and remove generator entity-reuse shortcuts.
5. **Re-train, Benchmark & Validate**: Train & evaluate domain models on both leakage-free internal splits (chronological + entity-disjoint + network-disjoint) and acquired external datasets, honestly reporting measured metrics and promotion gate outcomes.
