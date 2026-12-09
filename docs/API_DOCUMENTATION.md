# TRUSTGRAPH AI — API Documentation (`/api/v1`)

Interactive OpenAPI schemas are served live at `/docs` and `/redoc` when FastAPI (`uvicorn backend.api.main:app`) is running. All `/api/v1/*` routes enforce JWT Bearer auth (`Authorization: Bearer <token>`), 6-role RBAC (`require_permission`), `tenant_id` isolation, Pydantic v2 validation (`extra="forbid"`), and sliding-window rate limiting.

## 1. Authentication & Overview
- `POST /api/v1/auth/login` — Exchange email + password (Argon2id verified) for a signed HS256 JWT.
- `GET /api/v1/auth/me` — Retrieve authenticated user profile, tenant, role, and permissions.
- `GET /api/v1/overview` — Live aggregated KPIs, risk band distribution, and open priority cases.

## 2. Risk Scoring, Ingestion & Data Quality
- `POST /api/v1/transactions/score` — Synchronous Banking transaction scoring + causal graph signals + SHAP + case auto-creation (`Idempotency-Key` supported).
- `POST /api/v1/transactions/events` — Async event ingestion via Kafka/Redpanda or in-process bus with retry & DLQ.
- `POST /api/v1/claims/score` — Insurance claim risk & duplicate document scoring.
- `POST /api/v1/loan-applications/score` — Lending/NBFC application anomaly scoring (strictly free of protected characteristics).
- `POST /api/v1/ingest/{domain}/csv` — CSV batch upload (`banking`, `insurance`, `lending`), schema validation, DLQ capture, and `DataQualityReport`.
- `GET /api/v1/risk-assessments/{assessment_id}` — Detailed risk assessment record with SHAP drivers and rule hits.
- `GET /api/v1/data-quality` — Historical data quality metrics, DLQ events, and latest drift summary.
- `POST /api/v1/data-quality/run-drift` — Trigger statistical KS / Evidently drift check (`monitoring/drift.py`).

## 3. Graph Intelligence
- `GET /api/v1/accounts/{account_id}/network?depth=2&limit=80` — Account/entity neighborhood subgraph.
- `GET /api/v1/accounts/{account_id}/intelligence` — Velocity profile, counterparties, linked cases, and Node2Vec peer similarity.
- `GET /api/v1/claims/{claim_id}/network?depth=2&limit=80` — Claim-policy-provider-agent-payout subgraph.
- `GET /api/v1/graph/suspicious-networks` — Detected mule fan-in/out hubs, 3-hop circular flows, shared devices/IPs, and shared claim payment accounts.
- `GET /api/v1/graph/communities` — PageRank hubs, betweenness bridges, and modularity communities.

## 4. Investigation Cases, Copilot & Knowledge Base
- `GET /api/v1/cases` & `GET /api/v1/cases/{case_id}` — Tenant-scoped queues and full case details.
- `POST /api/v1/cases/{case_id}/notes` — Append investigation note (`NOTE`, `COPILOT_SUMMARY`, `ESCALATION`).
- `POST /api/v1/cases/{case_id}/assign` — Assign case ownership.
- `POST /api/v1/cases/{case_id}/review` — Record authorized human disposition + immutable `AuditLog`.
- `POST /api/v1/copilot/chat` — LangGraph read-only investigation copilot grounded in DB records, graph context, and FAISS regulatory/GNOTHEIA RAG (`requires_human_approval=True`).
- `GET /api/v1/knowledge-base` — Regulatory policy search (`?q=...&domain=...&include_gnotheia=true`).
- `GET /api/v1/knowledge-base/insurance-contexts` — Semantic search over indexed `GNOTHEIA v2` claim scenarios and rule checklists.

## 5. MLOps, Administration & Health Probes
- `GET /api/v1/models` & `GET /api/v1/models/{model_id}/performance` — Registry inventory & full holdout metrics.
- `POST /api/v1/models/{model_id}/promote` — Stage change (`APPROVED` / `ARCHIVED` rollback); strictly blocks unapproved models (`HTTP 400`).
- `GET /api/v1/users`, `POST /api/v1/users`, `PATCH /api/v1/users/{user_id}` — Administrator RBAC user management.
- `GET /api/v1/audit-logs` — Append-only audit log query.
- `GET /api/v1/settings` & `PATCH /api/v1/settings` — Runtime adapter state and risk band cutoff management.
- `GET /health/live`, `GET /health/ready`, `GET /metrics` — Liveness, DB readiness (`SELECT 1`), and Prometheus scrape endpoint.
