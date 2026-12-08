# Testing & Verification Guide

## Test Categories (`tests/`)
1. **Unit Tests (`tests/unit/`)**: Causal zero-leakage feature engineering, fairness checks, rules engine, promotion gates, graph cycle/hub detection, and FAISS policy metadata retrieval.
2. **Integration & E2E Tests (`tests/integration/`)**:
   - Workflow A: Banking scoring, idempotency, streaming ingestion, DLQ routing, graph traversal, Copilot brief, Senior Investigator review, and audit logging.
   - Workflow B: Insurance duplicate doc hash & early claim scoring, SIU escalation, and Lending anomaly scoring.
   - CSV batch ingestion, data quality reporting, model registry, health probes, and Prometheus metrics.
3. **Security Tests (`tests/security/`)**: Unauthenticated 401 enforcement, RBAC 403 enforcement, cross-tenant isolation, raw card/PAN rejection (422), log PII masking, and sliding-window rate limiting (429).
4. **Performance Tests (`tests/performance/`)**: Real-time scoring latency, graph traversal latency, and RAG search latency benchmarks.

## Running Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Frontend Verification
```powershell
cd apps\web
npm run build
```
