# TRUSTGRAPH AI — Installation & Deployment Guide

## 1. Local Zero-External-Infra Installation (Verified on Windows 11 / Python 3.14)

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
copy .env.example .env
# Edit .env and set a strong >=32-char JWT_SECRET_KEY before non-dev use
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m scripts.train_all
.\.venv\Scripts\python.exe -m scripts.generate_evaluation_report
.\.venv\Scripts\python.exe -m scripts.seed_all
.\.venv\Scripts\python.exe -m uvicorn backend.api.main:app --host 0.0.0.0 --port 8000
```

In a second terminal, install and start the Next.js 15 console:
```powershell
cd apps\web
npm ci
npm run build
npm run start
```

Open `http://localhost:3000` (API OpenAPI UI at `http://localhost:8000/docs`).

## 2. Docker Compose Stack (8 Services)
Ensure Docker Desktop / Engine is running, configure production secrets in `.env`, then launch:
```bash
docker compose -f docker-compose.yml config --quiet
docker compose up -d --build
docker compose ps
```
Services defined in `docker-compose.yml`: `postgres` (`5432`), `redis` (`6379`), `redpanda` (`9092`), `neo4j` (`7474`/`7687`), `prometheus` (`9090`), `grafana` (`3001`), `backend` (`8000`), and `web` (`3000`).

## 3. Verification Commands
```powershell
.\.venv\Scripts\python.exe -m alembic current
.\.venv\Scripts\python.exe -m scripts.run_leakage_audit
.\.venv\Scripts\python.exe -m ml.evaluation.provenance
.\.venv\Scripts\python.exe -m scripts.run_readiness_benchmarks
.\.venv\Scripts\python.exe -m pytest -v
```

## 4. Mandatory Pre-Production Hardening (Before Bank Rollout)
1. Terminate HTTPS via TLS reverse proxy / ingress and stop binding DB/Redis/Kafka/Neo4j ports directly to host interfaces.
2. Replace `.env` default secrets with Vault/KMS-injected keys and enforce fail-closed startup when `APP_ENV=production`.
3. Migrate frontend JWT persistence from `localStorage` to `HttpOnly; Secure; SameSite=Strict` cookies.
4. Decouple synchronous `shap.TreeExplainer` from `/transactions/score` and `scripts.train_all` from container startup `CMD`.
