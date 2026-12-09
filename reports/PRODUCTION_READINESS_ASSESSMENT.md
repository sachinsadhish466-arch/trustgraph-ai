# TRUSTGRAPH AI — Final Production Readiness Assessment

**Assessment Date:** 2026-12-09  
**Target Distinction:** Portfolio-Ready / Pilot Engineering Platform **vs.** Regulated Financial Institution Production System

---

## 1. Honest Verdict

| Readiness Tier | Verdict | Rationale |
|---|---|---|
| **Portfolio / Executive Architecture Demonstrator** | **READY** | Full-stack working software (`19` wired Next.js pages, FastAPI v1 API, SQLite/PostgreSQL, NetworkX/Neo4j, FAISS RAG + LangGraph, MLflow + SHAP, `25/25 pytest` passing, zero-leakage internal ML, honest external benchmark gating). |
| **Controlled Sandbox / Internal Pilot** | **CONDITIONALLY READY** | Requires starting Docker Compose stack (`Postgres`, `Redis`, `Redpanda`, `Neo4j`), validating live container healthchecks, and swapping `LLM_PROVIDER=mock` / dev JWT secret for vaulted environment credentials. |
| **Regulated Real Bank / NBFC / Insurer Production** | **NOT READY (BLOCKED)** | Multiple P0/P1 security, scale, resilience, compliance, and external generalisation gaps remain before real customer financial transactions can be scored in production. |

---

## 2. Blocking Gaps for Real-Institution Production Deployment

### Security & Privacy Gaps
1. **Browser Token Storage (`localStorage`):** `apps/web/src/lib/api.ts` stores JWTs in `localStorage`. Production banking UIs require `HttpOnly; Secure; SameSite=Strict` session cookies + CSRF defense.
2. **Fail-Open Dev Secret Defaults:** `backend/core/config.py` allows `APP_ENV=production` to boot if `JWT_SECRET_KEY` is accidentally left on its dev default; missing KMS/Vault integration.
3. **No TLS / Reverse Proxy Termination & Exposed Compose Ports:** Plain HTTP/Bolt/Kafka ports are bound directly in `docker-compose.yml`.
4. **CSV Upload Size Bound & Formula Neutralization:** `POST /api/v1/ingest/{domain}/csv` reads entire uploads without a pre-read `max_bytes` guard.
5. **Transitive `postcss` Advisories:** `npm audit` reported `0` critical, `1` high, `1` moderate advisories (`postcss <= 8.5.22` inside `next@15.5.12`).

### Performance, Scalability & Operations Gaps
6. **Synchronous Per-Request SHAP (`P95 = 3.82 s` at 8 Concurrent Workers):** Running `shap.TreeExplainer` synchronously inside `/transactions/score` plus single-writer SQLite bottlenecks concurrency locally (`8.55 req/s`).
7. **Docker Runtime Currently Stopped Locally:** Container-to-container Postgres/Redpanda/Neo4j/Prometheus/Grafana networking was config-validated (`exit=0`) in this turn, not live-probed.
8. **Manual Backup/DR Scripts:** PostgreSQL/Neo4j backup commands are documented in `docs/OPERATIONS_RUNBOOK.md`, not automated with tested restore pipelines.

### ML Generalisation & Monitoring Gaps
9. **External Unseen Graph Recall Below `80%` Gate:** `IBM AMLSim` improved from `64.80%` to `77.55%` recall (`F1 = 0.8497`), still **BLOCKED** under `>=80%` recall due to low-activity ring nodes (`51.88%` recall).
10. **Evidently HTML Snapshot Compatibility:** `monitoring/drift.py` fell back to SciPy KS tests cleanly (`evidently_html_generated: false` on `evidently==0.7.23`).

---

## 3. Master Component Classification Table

| Subsystem | Classification |
|---|---|
| Banking, Insurance & Lending Core Scoring APIs + Case Management | **VERIFIED** |
| Entity Graph Engine (`cutoff_ts` temporal filtering, Louvain/PageRank/Node2Vec) | **VERIFIED** |
| Agentic Copilot & Regulatory + GNOTHEIA v2 RAG (`mock` synthesizer) | **VERIFIED** |
| Auth, Argon2id, 6-Role RBAC, Tenant Isolation, PII Masking & Audit Log | **VERIFIED** |
| MLOps Model Registry, Promotion Gate Blocking & Rollback | **VERIFIED** |
| Automated Test Suite (`25/25 pytest` passing) & Frontend Route Wiring (`19/19`) | **VERIFIED** |
| Drift Monitoring (`KS` active, Evidently HTML disabled) | **PARTIALLY VERIFIED** |
| Docker Compose Multi-Service Stack & Upload Hardening | **PARTIALLY VERIFIED** |
| External Multi-Network AMLSim & Hardened Insurance Models | **BLOCKED** |
| Enterprise TLS, HttpOnly Cookies, KMS Secrets, Async SHAP Queue & Live Cluster Load Test | **NOT IMPLEMENTED** |
