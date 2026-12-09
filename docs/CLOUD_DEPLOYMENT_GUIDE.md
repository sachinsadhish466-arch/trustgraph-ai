# TRUSTGRAPH AI — Cloud & Portfolio Deployment Guide

> **Portfolio Disclaimer:** TRUSTGRAPH AI is an independently developed financial crime intelligence and risk analytics demonstrator using synthetic data only. It is **not** a production banking deployment.

---

## 1. Recommended Cloud Architecture Split

| Component | Recommended Managed Target | Why This Separation |
|---|---|---|
| **Frontend (`apps/web`)** | **Vercel** (`apps/web/vercel.json`) | Next.js App Router + static/SSR edge delivery without bundling heavy Python ML wheels. |
| **Backend + ML + RAG (`backend/`, `ml/`, `graph/`, `rag/`)** | **Render** (`render.yaml`) or Railway / Fly.io Docker Container | Python `3.12-slim` container (`infra/docker/Dockerfile.backend`) runs FastAPI, LightGBM, XGBoost, SHAP, FAISS, NetworkX, and LangGraph cleanly (`~1.5 GB` image, requires container runtime—cannot run in serverless Vercel functions). |
| **Relational DB** | **Render Managed PostgreSQL** (`render.yaml`) / Supabase | Persists transactions, claims, loans, risk assessments, investigation cases, audit logs, and model registry across container restarts. |
| **Graph DB (Optional)** | **Neo4j AuraDB Free** (`NEO4J_ENABLED=true`) or embedded NetworkX fallback | Falls back automatically to tenant-scoped `NetworkX` (`GraphIntelligenceStore`) if Neo4j is disabled. |
| **LLM Provider** | **Mock Mode (`LLM_PROVIDER=mock`)** or Gemini/OpenAI via env secret | Deterministic offline grounded synthesis works with zero external API keys; set `LLM_PROVIDER=gemini` + `GEMINI_API_KEY` in platform secrets to enable live synthesis. |

---

## 2. Step-by-Step Cloud Deployment (Zero Secrets in Git)

### Step A — Deploy Backend API & PostgreSQL on Render
1. Push repository to GitHub (all `data/synthetic/*.parquet` and `.db` files remain excluded by `.gitignore`, while manifests and scripts are tracked).
2. In **Render Dashboard**, select **New → Blueprint** and point to `render.yaml` in this repository.
3. Render automatically provisions `trustgraph-ai-db` (PostgreSQL) and builds `trustgraph-ai-api` via `infra/docker/Dockerfile.backend`, generating a secure `JWT_SECRET_KEY` and setting `ALLOW_INSECURE_DEMO_SECRET=false`.
4. After first deploy completes, verify `https://<your-render-service>.onrender.com/health/ready` returns `{"status": "ready", "database": "ok", ...}`.

### Step B — Deploy Frontend on Vercel & Bind `trustgraph.sbbusinesssolutions.in`
1. In your existing **Vercel Dashboard**, create a **new independent project** (`trustgraph-ai`) importing `https://github.com/sachinsadhish466-arch/trustgraph-ai` (`branch: main`) — do **not** alter any existing Vercel projects.
2. Set **Framework Preset** to `Next.js` and **Root Directory** to `apps/web`.
3. Add Environment Variable (Preview + Production):
   - `NEXT_PUBLIC_API_URL` = `https://<your-render-service>.onrender.com/api/v1`
4. Deploy. Vercel builds using `apps/web/vercel.json` and attaches `X-Content-Type-Options`, `X-Frame-Options`, and `Referrer-Policy` headers.
5. In the new `trustgraph-ai` Vercel project → **Settings → Domains**, add `trustgraph.sbbusinesssolutions.in`.
6. At your DNS provider for `sbbusinesssolutions.in`, add ONLY the subdomain record recommended by Vercel (typically a `CNAME` record for host `trustgraph` pointing to `cname.vercel-dns.com` or the project-specific target shown in Vercel) — leaving apex `@`, `www`, `MX`, and all existing website records untouched.
7. Update `CORS_ORIGINS` on Render (`render.yaml`) to include `https://trustgraph.sbbusinesssolutions.in`.

### Step C — Local Full-Stack Container Stack (`Docker Compose`)
1. Ensure Docker Desktop engine is running locally.
2. Run:
   ```powershell
   docker compose up --build
   ```
3. Access Web UI at `http://localhost:3000`, FastAPI Docs at `http://localhost:8000/docs`, Prometheus at `http://localhost:9090`, Grafana at `http://localhost:3001`, and Neo4j Browser at `http://localhost:7474`.
