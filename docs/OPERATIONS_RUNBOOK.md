# Operations Runbook

## Health & Monitoring
- **Liveness**: `GET /health/live` -> `{"status": "alive"}`
- **Readiness**: `GET /health/ready` -> verifies database connectivity (`SELECT 1`)
- **Metrics**: `GET /metrics` scraped by Prometheus (`infra/monitoring/prometheus.yml`) and visualized in Grafana (`:3001`).

## Backup & Recovery
- **PostgreSQL**: Daily `pg_dump -Fc trustgraph > backup.dump` and `pg_restore -d trustgraph backup.dump`.
- **Neo4j**: `neo4j-admin database dump neo4j` or rebuild deterministically from relational records via `GraphIntelligenceStore.sync_from_db`.
- **Model Artifacts**: Versioned `.joblib` bundles in `ml/artifacts/` tracked alongside `model_registry` rows and MLflow SQLite store.

## Incident Procedures
- **Model Regression / Drift Spike**: Run `POST /api/v1/data-quality/run-drift`, inspect Evidently KS summary, and roll back via `POST /api/v1/models/{previous_model_id}/promote` with `stage="APPROVED"`.
- **DLQ Backlog**: Inspect `GET /api/v1/data-quality` `dead_letter_events`, fix upstream schema mismatch, and replay corrected events.
