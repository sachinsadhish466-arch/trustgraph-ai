# Deployment Guide

## 1. Local Development (Zero External Infra Required)
1. Copy `.env.example` to `.env` and set a strong `JWT_SECRET_KEY`.
2. Install Python dependencies into `.venv` (`pip install -r requirements.txt`).
3. Run migrations, train models, and seed synthetic data:
   - `python -m alembic upgrade head`
   - `python -m scripts.train_all`
   - `python -m scripts.seed_all`
4. Start API: `uvicorn backend.api.main:app --host 0.0.0.0 --port 8000`
5. Start Frontend: `cd apps/web && npm install && npm run dev`

## 2. Docker Compose Deployment
```bash
docker compose up -d --build
```
Services started: PostgreSQL 16, Redis 7, Redpanda (Kafka-compatible), Neo4j 5, Prometheus, Grafana, FastAPI Backend (`:8000`), Next.js Frontend (`:3000`).

## 3. Cloud Readiness (AWS / Azure / GCP)
- Container images (`infra/docker/Dockerfile.backend`, `Dockerfile.web`) are stateless and environment-configured for ECS/EKS, Azure Container Apps, or Cloud Run/GKE.
- Managed services mapping: RDS/Cloud SQL (PostgreSQL), ElastiCache/Memorystore (Redis), MSK/Confluent (Kafka), Neo4j Aura, and Secret Manager for `JWT_SECRET_KEY` and LLM API keys.
