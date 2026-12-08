# API Reference (`/api/v1`)

Interactive OpenAPI documentation is available at `/docs` and `/redoc` when the FastAPI server is running.

## Authentication & Overview
- `POST /api/v1/auth/login` — Exchange email + password for a signed JWT bearer token.
- `GET /api/v1/auth/me` — Retrieve authenticated user profile, tenant, and permissions.
- `GET /api/v1/overview` — Live aggregated KPIs, risk band distribution, and priority cases.

## Risk Scoring & Streaming Ingestion
- `POST /api/v1/transactions/score` — Real-time Banking scoring (supports `Idempotency-Key` header).
- `POST /api/v1/transactions/events` — Async event ingestion into Kafka/Redpanda or in-process bus with DLQ.
- `POST /api/v1/claims/score` — Real-time Insurance claim risk scoring.
- `POST /api/v1/loan-applications/score` — Real-time NBFC/Lending anomaly scoring.
- `POST /api/v1/ingest/{domain}/csv` — CSV batch upload with schema validation and `DataQualityReport`.
- `GET /api/v1/risk-assessments/{assessment_id}` — Retrieve full assessment with SHAP drivers and rules.

## Graph Intelligence
- `GET /api/v1/accounts/{account_id}/network?depth=2&limit=80` — Entity neighborhood subgraph.
- `GET /api/v1/accounts/{account_id}/intelligence` — Behavioral velocity, counterparties, linked cases & Node2Vec similar peers.
- `GET /api/v1/claims/{claim_id}/network?depth=2&limit=80` — Insurance claim relationship subgraph.
- `GET /api/v1/graph/suspicious-networks` — Mule hubs, circular 3-hop flows, shared devices, insurance payment clusters.
- `GET /api/v1/graph/communities` — PageRank centrality hubs, betweenness bridges, and modularity communities.

## Investigation Case Management & Copilot
- `GET /api/v1/cases` — List cases filtered by `domain`, `status`, `priority`.
- `GET /api/v1/cases/{case_id}` — Case details, assessment, and notes.
- `POST /api/v1/cases/{case_id}/notes` — Add analyst note or escalation note.
- `POST /api/v1/cases/{case_id}/assign` — Assign case to investigator.
- `POST /api/v1/cases/{case_id}/review` — Record authorized disposition and immutable audit log.
- `POST /api/v1/copilot/chat` — LangGraph AI Investigation Copilot grounded in DB + FAISS RAG.
- `GET /api/v1/knowledge-base` — Search/browse indexed regulatory documents.

## MLOps, Administration & Health
- `GET /api/v1/models` & `GET /api/v1/models/{model_id}/performance` — Registry & measured evaluation reports.
- `POST /api/v1/models/{model_id}/promote` — Stage promotion or rollback (enforces >85% accuracy gate).
- `GET /api/v1/data-quality` & `POST /api/v1/data-quality/run-drift` — DQ reports, DLQ, and Evidently drift.
- `GET /api/v1/users`, `POST /api/v1/users`, `PATCH /api/v1/users/{user_id}` — Admin user management.
- `GET /api/v1/audit-logs` — Immutable audit log viewer.
- `GET /api/v1/settings`, `PATCH /api/v1/settings` — Runtime config & risk band cutoffs.
- `GET /health/live`, `GET /health/ready`, `GET /metrics` — Probes & Prometheus metrics.
