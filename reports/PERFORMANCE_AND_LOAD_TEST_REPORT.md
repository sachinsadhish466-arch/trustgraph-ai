# TRUSTGRAPH AI — Performance & Load Test Report

**Benchmark Script:** `.\.venv\Scripts\python.exe -m scripts.run_readiness_benchmarks`  
**Raw Telemetry:** [readiness_benchmarks.json](file:///d:/Banking_project/reports/leakage_audit/readiness_benchmarks.json)  
**Test Mode:** Local single-process FastAPI `TestClient` + SQLite (`WAL`) + NetworkX + FAISS (`mock` LLM). **Not a distributed multi-node cluster benchmark.**

---

## 1. Host Machine Specifications (Measured)
- **OS:** `Windows-11-10.0.26300-SP0` (`AMD64`)
- **CPU:** `Intel64 Family 6 Model 154 Stepping 3, GenuineIntel` (`12` logical cores)
- **Memory:** `7.68 GB` Total Physical RAM (`0.79 GB` available free RAM during benchmark)
- **Python:** `3.14.10`

---

## 2. Measured Latency, Throughput & Concurrency

### A. Single-Request Endpoint Latency
| Endpoint / Operation | Samples | Mean (ms) | P50 (ms) | P95 (ms) | P99 (ms) | Max (ms) |
|---|---:|---:|---:|---:|---:|---:|
| `GET /health/ready` (DB `SELECT 1`) | 25 | `9.91` | `9.97` | `11.67` | `12.15` | `12.29` |
| `GET /api/v1/cases` (SQL query) | 20 | `18.70` | `17.34` | `26.22` | `31.44` | `32.74` |
| `GET /api/v1/accounts/{id}/network` | 20 | `29.66` | `27.30` | `44.03` | `52.37` | `54.46` |
| `POST /api/v1/copilot/chat` (`mock` LLM + RAG + DB + Graph) | 10 | `70.59` | `65.91` | `98.38` | `106.62` | `108.68` |
| `POST /api/v1/transactions/score` (ML + SHAP + Graph + DB) | 30 | `183.22` | `102.44` | `230.22` | `1454.07` | `1951.94` |

*(Cold-start bundle load + initial `shap.TreeExplainer` instantiation accounts for the `1951.94 ms` first-request spike; steady-state P50 is `102.44 ms`.)*

### B. Concurrent Scoring Workload (`ThreadPoolExecutor`, 8 Workers x 40 Requests)
- **Successes (`200 OK`):** `40 / 40` (`0` errors, `0` failed assertions)
- **Wall Time:** `4.677 s` -> **`8.55 req/sec`** sustained locally
- **Concurrent Latency:** `Mean = 764.52 ms`, `P50 = 187.85 ms`, **`P95 = 3824.07 ms`**, `Max = 4644.46 ms`

### C. Streaming Ingestion, Batch ETL & Drift Timing
- **Streaming Pipeline (`100` events -> `90` valid + `5` duplicate + `5` invalid/DLQ):** `8.549 s` (**`11.70 events/sec`** synchronous local DB/SHAP path).
- **Batch ETL (`5,000` banking rows via `pandas` engine):** `0.575 s` (`PySpark` not installed on this Windows host).
- **Drift Analysis (`monitoring/drift.py`, `3000` ref vs `2000` cur rows):** `7.336 s`, `evidently_html_generated: false` (KS fallback ran cleanly).
- **CPU / Wall Time:** `38.02 s` process CPU time over `34.48 s` total benchmark wall time (RSS memory probe via `psapi` returned `0.0 MB` unavailable inside wrapper).

---

## 3. Identified Performance Bottlenecks
1. **Synchronous `shap.TreeExplainer` in HTTP Critical Path:** Computing SHAP explanations synchronously inside every `/transactions/score` call adds ~`40–80 ms` per event and dominates 8-worker concurrency tail latency (`P95 = 3.82 s`). Move SHAP generation to async background workers or compute on-demand / only for `MEDIUM+` risk bands in production.
2. **Single-Writer SQLite Lock Under Concurrency:** Local SQLite serializes concurrent writes (`P95 = 3.82 s` at 8 threads). Production concurrency requires PostgreSQL connection pooling and multi-worker `uvicorn`/`gunicorn` deployment.
3. **In-Memory Single-Process `GraphIntelligenceStore`:** Synchronous `NetworkX` lock blocks multi-worker horizontal scaling unless Neo4j / Redis shared state handles graph enrichment across workers.
