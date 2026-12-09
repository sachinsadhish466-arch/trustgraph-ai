# TRUSTGRAPH AI — System Architecture

## 1. Monorepo Layout
- `apps/web/`: Next.js 15 + React 19 + TypeScript + Tailwind CSS enterprise console (`19` operational `page.tsx` routes, all API-wired).
- `backend/`: FastAPI application, versioned REST API v1, SQLAlchemy 2 ORM, RBAC security, rate limiter, scoring orchestration, and LangGraph copilot.
- `ml/`: Domain-isolated causal feature engineering (`banking`, `insurance`, `lending`, separated `ml/lending/credit_risk.py`), feature provenance gate (`ml/evaluation/provenance.py`), multi-model training, calibration, SHAP explainability, rules engine, and model registry promotion gates.
- `graph/`: Dual-backend entity graph engine (Neo4j Cypher mirror + NetworkX in-memory store with `cutoff_ts` strict temporal filtering).
- `rag/`: FAISS vector store indexing curated RBI, FIU-IND, IRDAI policies (`PolicyVectorStore`) and GNOTHEIA v2 insurance scenarios (`GnotheiaContextStore`).
- `streaming/`: Event-driven transaction pipeline supporting Kafka/Redpanda (`aiokafka`) and an in-process async bus with idempotency, retries, and DLQ.
- `database/`: Alembic schema migrations (`0001_initial`) and deterministic disjoint-pool synthetic data generators/seeders.
- `monitoring/`: Evidently/SciPy KS feature drift analysis (`monitoring/drift.py`) and Prometheus/Grafana/OpenTelemetry instrumentation.
- `tests/` & `reports/`: Unit, integration, E2E, security, performance, and governance regression tests (`25/25` passing), plus machine-verified audit reports.

## 2. Real-Time Scoring & Investigation Pipeline

```mermaid
flowchart TD
    In["Transaction / Claim / Loan Event"] --> Schema["Pydantic Schema & Token Validation"]
    Schema -->|Invalid| DLQ["Dead-Letter Queue (DeadLetterEvent)"]
    Schema -->|Valid| Idem["Idempotency & Duplicate Check"]
    Idem --> Hist["Causal Historical Feature Retrieval"]
    Hist --> GraphSig["Graph Signals (Fan-in, Cycles, Shared Identifiers)"]
    GraphSig --> Inference["Calibrated LightGBM + XGBoost + Isolation Forest + Rules"]
    Inference --> SHAP["SHAP TreeExplainer Attribution"]
    SHAP --> Risk["RiskAssessmentRecord (0-100, Configurable Band)"]
    Risk -->|HIGH / CRITICAL| Case["InvestigationCase + Initial Note"]
    Case --> Copilot["LangGraph Read-Only Evidence & FAISS RAG Copilot"]
    Copilot --> Review["Human Reviewer Disposition + Immutable Audit Log"]
```

## 3. Infrastructure Adapters & Fallbacks
- **Relational DB**: PostgreSQL via `psycopg` in Docker/production; SQLite WAL locally when Postgres is absent.
- **Graph Store**: Neo4j (`NEO4J_ENABLED=true`) mirrored with NetworkX; runs natively on NetworkX when Neo4j is disabled.
- **Streaming**: Redpanda/Kafka (`KAFKA_ENABLED=true`) or in-process async event pipeline.
- **Rate Limiter**: Redis sliding window (`REDIS_ENABLED=true`) or thread-safe in-memory sliding window.
- **LLM Provider**: Configurable `mock` (deterministic grounded synthesizer), `gemini`, or `openai`.
