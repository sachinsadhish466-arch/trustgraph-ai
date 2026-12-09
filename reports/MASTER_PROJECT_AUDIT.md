# TRUSTGRAPH AI — Master Pre-Completion Repository Audit

**Audit Date:** 2026-12-09  
**Git Baseline Verified:** Branch `main` @ `eda7524b0b42e85b51ee73f45681fdc0466ffb45`  
**Previous Completed Foundations:** Phase 1 (Joint Entity Isolation), Phase 1B (Synthetic Topology Reconstruction), Phase 1C (Parquet Materialisation & SHA-256 Checksums, `50/50 pytest` passing)

---

## 1. Subsystem Inventory & Gap Analysis

### A. Frozen Data & Versioning (`data/`)
- **Status:** **IMPLEMENTED & VERIFIED** (`Phase 1C PASS`).
- **Artifacts:** `banking_v1.parquet` (`5,000`), `insurance_v1.parquet` (`2,600`), `lending_v1.parquet` (`2,600`), `hard_banking_v1.parquet` (`4,000`), `12` isolated splits under `data/processed/`, `data/manifests/{SHA256SUMS,dataset_manifest.json,split_manifest.json}`.
- **Gap Found:** `data/trustgraph.db` (`2.37 MB`) still holds stale pre-Phase-1B demo seed rows (`acct_0001`, `1,360` tx) and stale `v1.0.0` model registry rows from before Phase 1B cohort reconstruction.

### B. Machine Learning & Model Governance (`ml/`)
- **Status:** **PARTIALLY IMPLEMENTED / STALE MODELS**.
- **Gaps Found:**
  1. `ml/training/trainer.py::train_all_models` still calls `generate_*_dataset()` on-the-fly with simple chronological slicing rather than consuming the frozen Phase 1C unseen-entity Parquet partitions (`data/processed/{domain}/{train,validation,test}.parquet`).
  2. `dormant_reactivation` still lacks a calibrated/rule-assisted classifier (`ROC-AUC 0.9999`, `F1 0.0000` in zero-shot audit due to threshold/calibration shift `[0.0126..0.1920]` vs `0.25` cutoff).
  3. `hard_banking` benchmark has not been trained & evaluated against its frozen Phase 1C splits (`data/processed/hard_banking/`).
  4. `torch` / `torch_geometric` are **not installed** in the Python `3.14.10` `.venv`; therefore `PyTorch Geometric` experiments require a compatible NumPy inductive 2-hop GraphSAGE message-passing implementation rather than PyG C++ extensions.
  5. Existing `IBM AMLSim` generalisation (`77.55%` recall) remains `BLOCKED` below the `80%` mandatory gate due to peripheral ring nodes.

### C. Graph Intelligence (`graph/`)
- **Status:** **IMPLEMENTED** (`GraphIntelligenceStore`, temporal `cutoff_ts`, PageRank, Louvain communities, 3-hop circular flow detection, Node2Vec cosine peer similarity, optional Neo4j Bolt sync).
- **Gap Found:** Risk propagation / multi-hop neighborhood aggregation works cleanly in `graph/store.py`, but Neo4j live Bolt connectivity depends on an active Docker daemon (`dockerDesktopLinuxEngine` currently stopped locally).

### D. RAG & Agentic Copilot (`rag/`, `backend/agents/copilot.py`)
- **Status:** **IMPLEMENTED (`mock` synthesizer verified; live keys absent)**.
- **Details:** LangGraph `StateGraph` (`classify_intent` -> `retrieve_evidence` -> `synthesize_response`) with read-only tenant-scoped DB/graph tools, FAISS policy regulatory RAG + GNOTHEIA v2 claim-context index, mandatory `requires_human_approval: true`, and Gemini/OpenAI HTTP adapters.
- **Gap Found:** `GEMINI_API_KEY` and `OPENAI_API_KEY` are unset in environment; live external LLM inference is unavailable unless keys are supplied at runtime. Deterministic grounded mock mode works cleanly.

### E. Backend APIs & Security (`backend/`)
- **Status:** **IMPLEMENTED** (`37` FastAPI v1 endpoints wired to SQLAlchemy DB, Argon2id JWT auth, 6-role RBAC, tenant isolation, PII masking, rate limiter, Prometheus `/metrics`, `/health/live`, `/health/ready`).
- **Gaps Found (Security & Readiness):**
  1. `POST /api/v1/ingest/{domain}/csv` reads entire uploaded file into memory without a `max_bytes` guard.
  2. `backend/core/config.py` permits `APP_ENV=production` to boot using the insecure default `JWT_SECRET_KEY` without failing closed or raising a startup configuration guard.
  3. `/health/ready` checks SQLite/Postgres `SELECT 1` only; does not report loaded ML artifact count or graph readiness.

### F. Frontend Integration (`apps/web/`)
- **Status:** **19 NEXT.JS PAGES IMPLEMENTED & API-WIRED**, **PARTIAL UX/INTEGRATION GAPS FOUND**:
  1. **Stale Hardcoded Entity Defaults:** `graph/page.tsx` (`acct_0485`), `copilot/page.tsx` (`acct_0485`), `banking/accounts/page.tsx` (`acct_0485`), `banking/transactions/page.tsx` (`acct_0012`/`acct_0492`), `insurance/page.tsx` (`clm_cust_0210`/`prov_0112`), and `lending/page.tsx` (`app_cust_0510`/`ldev_ring_02`) reference legacy pre-Phase-1B IDs! Deep-linking `/networks` -> `/graph` also ignores `?entity=` query parameter.
  2. **Mobile Navigation Missing:** `AppShell.tsx` hides the sidebar (`hidden md:flex`) with no mobile drawer menu button.
  3. **Incomplete Loading / Error States:** `models/page.tsx`, `networks/page.tsx`, `banking/transactions/page.tsx`, `insurance/page.tsx`, and `lending/page.tsx` lack full loading/error states or disable guards on all actions.
  4. **Public Synthetic Demo Banner Missing:** Explicit public portfolio disclaimer ("Synthetic Data Only — Portfolio Demonstrator") is not shown in the shell header/banner.

### G. Infrastructure, Deployment & Portfolio Assets
- **Status:** **PARTIALLY COMPLETE**.
- **Existing:** `docker-compose.yml`, `infra/docker/Dockerfile.{backend,web}`, `infra/monitoring/`, `.github/workflows/ci.yml`.
- **Gaps Found:** Docker Desktop engine daemon is stopped locally; no `VERCEL_TOKEN` / `RENDER_API_KEY` / `RAILWAY_TOKEN` / `FLY_API_TOKEN` configured. Missing cloud PaaS manifests (`render.yaml`, `apps/web/vercel.json`, `docs/CLOUD_DEPLOYMENT_GUIDE.md`), `Dockerfile.backend` runs `train_all` uncached on boot, and `portfolio/` LinkedIn launch materials (`LINKEDIN_LAUNCH_POST.md`, etc.) do not yet exist.
