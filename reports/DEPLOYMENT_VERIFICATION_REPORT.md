# TRUSTGRAPH AI — Deployment Verification Report

**Verification Date:** 2026-12-09  
**Classification:** **PARTIALLY VERIFIED** *(Config/Migrations/Local Runtime Verified; Local Docker Desktop Daemon Stopped at Time of Audit)*

---

## 1. Component Verification Checklist

| Component | Artifact Checked | Command / Evidence | Status |
|---|---|---|---|
| **Dockerfiles** | `infra/docker/Dockerfile.backend` (`python:3.12-slim`), `infra/docker/Dockerfile.web` (`node:22-alpine` 2-stage build) | Inspected; runs `alembic upgrade head && python -m scripts.train_all && python -m scripts.seed_all && uvicorn ...` | **VERIFIED (Static)** |
| **Docker Compose Config** | `docker-compose.yml` (8 services: `postgres:16-alpine`, `redis:7-alpine`, `redpanda:v24.2.4`, `neo4j:5.24-community`, `prometheus:v2.55.1`, `grafana:11.3.0`, `backend`, `web`) | `docker compose -f docker-compose.yml config --quiet` -> `exit=0` | **VERIFIED (Syntax)** |
| **Live Container Runtime** | Docker Desktop Engine (`docker compose ps`) | `failed to connect to the docker API at npipe:////./pipe/dockerDesktopLinuxEngine` — Docker Desktop was stopped during this audit turn | **PARTIALLY VERIFIED** *(Not running live at audit time)* |
| **Database Migrations** | `alembic.ini`, `database/migrations/versions/0001_initial_schema.py` | `.\.venv\Scripts\python.exe -m alembic current` -> `0001_initial (head)` | **VERIFIED** |
| **Health Probes & Metrics** | `GET /health/live`, `GET /health/ready`, `GET /metrics` | Verified in `backend/api/main.py` & benchmark run (`25/25` `/health/ready` `200 OK`, P50 `9.97 ms`) | **VERIFIED** |
| **Monitoring & Dashboards** | `infra/monitoring/prometheus.yml`, `grafana/provisioning/*`, `trustgraph_overview.json` | Scrapes `backend:8000/metrics` every `15s`; Grafana provisioning & JSON dashboard verified | **VERIFIED (Config)** |
| **Next.js Production Build Artifacts** | `apps/web/.next/BUILD_ID` | Build ID `DzgCzZwuO2bW2nVlxks-1` present on disk | **VERIFIED** |
| **CI/CD Pipeline** | `.github/workflows/ci.yml` | Runs `alembic`, `train_all`, `pytest`, `npm ci`, `npm audit --audit-level=critical`, `npm run build` | **VERIFIED (Config)** |
| **Persistent Volumes & Backups** | `pg_data`, `neo4j_data`; `docs/OPERATIONS_RUNBOOK.md` | Postgres & Neo4j named volumes declared; `pg_dump` / `neo4j-admin` documented (automated cron backup scripts **not** implemented) | **PARTIALLY VERIFIED** |

---

## 2. Deployment Risks Identified Before Production Rollout
1. **No TLS / Reverse Proxy Termination in `docker-compose.yml`:** Services bind plain HTTP/Bolt/Kafka ports (`8000`, `3000`, `5432`, `6379`, `9092`, `7474`, `7687`, `9090`, `3001`) directly to host interfaces without TLS certificates or internal network segmentation.
2. **Startup Coupling in `Dockerfile.backend`:** Container `CMD` runs `scripts.train_all` + `scripts.seed_all` on every startup, which slows cold boots and is inappropriate for multi-replica production scaling (training should run as an offline CI/MLflow pipeline job).
3. **Default Credentials in Fallback Config:** `docker-compose.yml` and `.env.example` include fallback dev values (`trustgraph_dev`, `trustgraph_neo4j_dev`, `change-me-in-production-32chars-minimum`) without an environment fail-closed check if `APP_ENV=production`.
4. **Windows Docker Runtime State:** Because Docker Desktop was stopped during this turn, live container-to-container networking (`PostgreSQL`, `Redpanda`, `Neo4j`, `Prometheus`, `Grafana`) was not re-probed live.
