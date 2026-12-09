"""Section 4: Reproducible Local Performance, Concurrency, Throughput, and Resource Benchmarks."""

import asyncio
from concurrent.futures import ThreadPoolExecutor
import ctypes
from datetime import datetime, timedelta, timezone
import json
import os
from pathlib import Path
import platform
import tempfile
import time
from typing import Any

from fastapi.testclient import TestClient
import numpy as np

from database.seed.generators import generate_banking_dataset
from ml.features.batch_etl import run_batch_feature_etl
from monitoring.drift import run_drift_analysis
from streaming.pipeline import StreamingEventPipeline


def _get_machine_specs() -> dict[str, Any]:
    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [
            ("dwLength", ctypes.c_uint32),
            ("dwMemoryLoad", ctypes.c_uint32),
            ("ullTotalPhys", ctypes.c_uint64),
            ("ullAvailPhys", ctypes.c_uint64),
            ("ullTotalPageFile", ctypes.c_uint64),
            ("ullAvailPageFile", ctypes.c_uint64),
            ("ullTotalVirtual", ctypes.c_uint64),
            ("ullAvailVirtual", ctypes.c_uint64),
            ("sullAvailExtendedVirtual", ctypes.c_uint64),
        ]

    mem = MEMORYSTATUSEX()
    mem.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))

    return {
        "os": platform.platform(),
        "architecture": platform.machine(),
        "processor": platform.processor(),
        "logical_cpu_cores": os.cpu_count(),
        "total_ram_gb": round(mem.ullTotalPhys / (1024**3), 2),
        "available_ram_gb": round(mem.ullAvailPhys / (1024**3), 2),
        "python_version": platform.python_version(),
    }


def _get_process_rss_mb() -> float:
    class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
        _fields_ = [
            ("cb", ctypes.c_uint32),
            ("PageFaultCount", ctypes.c_uint32),
            ("PeakWorkingSetSize", ctypes.c_size_t),
            ("WorkingSetSize", ctypes.c_size_t),
            ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPagedPoolUsage", ctypes.c_size_t),
            ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
            ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
            ("PagefileUsage", ctypes.c_size_t),
            ("PeakPagefileUsage", ctypes.c_size_t),
        ]

    pmc = PROCESS_MEMORY_COUNTERS()
    pmc.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
    handle = ctypes.windll.kernel32.GetCurrentProcess()
    ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(pmc), pmc.cb)
    return round(pmc.WorkingSetSize / (1024**2), 2)


def _lat_stats(samples_ms: list[float]) -> dict[str, float]:
    arr = np.asarray(samples_ms, dtype=float)
    return {
        "n": len(samples_ms),
        "mean_ms": round(float(np.mean(arr)), 2),
        "p50_ms": round(float(np.percentile(arr, 50)), 2),
        "p95_ms": round(float(np.percentile(arr, 95)), 2),
        "p99_ms": round(float(np.percentile(arr, 99)), 2),
        "max_ms": round(float(np.max(arr)), 2),
    }


def run_benchmarks(output_path: str = "reports/leakage_audit/readiness_benchmarks.json") -> dict[str, Any]:
    specs = _get_machine_specs()
    tmp_dir = tempfile.mkdtemp(prefix="tg_bench_")
    os.environ["DATABASE_URL"] = f"sqlite:///{Path(tmp_dir) / 'bench.db'}"
    os.environ["MLFLOW_TRACKING_URI"] = f"sqlite:///{Path(tmp_dir) / 'bench_mlflow.db'}"
    os.environ["RATE_LIMIT_REQUESTS_PER_MINUTE"] = "2000"

    from backend.core.config import get_settings
    from backend.core.database import Base, SessionLocal, engine
    from backend.api.main import create_app
    from backend.security.rate_limit import reset_rate_limiter
    from ml.training.registry import register_trained_models

    get_settings.cache_clear()
    reset_rate_limiter(2000)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)

    # Register saved models
    eval_path = Path("ml/artifacts/evaluation_summary.json")
    if eval_path.exists():
        db = SessionLocal()
        try:
            register_trained_models(db, json.loads(eval_path.read_text(encoding="utf-8")))
        finally:
            db.close()

    app = create_app()
    rss_start = _get_process_rss_mb()
    cpu_start = time.process_time()
    wall_start = time.perf_counter()

    results: dict[str, Any] = {
        "benchmarked_at": datetime.now(timezone.utc).isoformat(),
        "environment_mode": "Local single-process FastAPI TestClient + SQLite (WAL) + NetworkX + FAISS (not multi-node production cluster)",
        "machine_specs": specs,
    }

    with TestClient(app) as client:
        tok = client.post(
            "/api/v1/auth/login",
            json={"email": "investigator@trustgraph.ai", "password": "TrustGraph@Investigator1"},
        ).json()["access_token"]
        headers = {"Authorization": f"Bearer {tok}"}

        # 1. Health & Auth latency
        health_ms, cases_ms, net_ms, copilot_ms, score_ms = [], [], [], [], []
        for _ in range(25):
            t0 = time.perf_counter()
            r = client.get("/health/ready")
            assert r.status_code == 200
            health_ms.append((time.perf_counter() - t0) * 1000.0)

        for i in range(30):
            tx = {
                "schema_version": "1.0",
                "transaction_id": f"tx_bench_{i:05d}",
                "timestamp": (datetime(2026, 12, 1, 10, 0, tzinfo=timezone.utc) + timedelta(seconds=i * 5)).isoformat(),
                "sender_account_token": f"acct_bench_s_{i % 6}",
                "receiver_account_token": "acct_bench_hub_01",
                "amount": 18000.0 + i * 250.0,
                "currency": "INR",
                "transaction_type": "UPI_P2P",
                "payment_channel": "MOBILE_APP",
                "device_token": f"dev_bench_{i % 3}",
                "ip_token": f"ip_bench_{i % 3}",
                "beneficiary_age": 3,
                "transaction_status": "COMPLETED",
            }
            t0 = time.perf_counter()
            r = client.post("/api/v1/transactions/score", json=tx, headers=headers)
            assert r.status_code == 200, r.text
            score_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(20):
            t0 = time.perf_counter()
            assert client.get("/api/v1/cases", headers=headers).status_code == 200
            cases_ms.append((time.perf_counter() - t0) * 1000.0)

            t0 = time.perf_counter()
            assert client.get("/api/v1/accounts/acct_bench_hub_01/network?depth=2&limit=50", headers=headers).status_code == 200
            net_ms.append((time.perf_counter() - t0) * 1000.0)

        for _ in range(10):
            t0 = time.perf_counter()
            assert client.post(
                "/api/v1/copilot/chat",
                json={"question": "RBI mule monitoring rules for acct_bench_hub_01", "domain": "banking", "entity_id": "acct_bench_hub_01"},
                headers=headers,
            ).status_code == 200
            copilot_ms.append((time.perf_counter() - t0) * 1000.0)

        # 2. Concurrent Users Simulation (8 threads x 40 scoring/read requests)
        def _worker(idx: int) -> tuple[int, float]:
            t0 = time.perf_counter()
            resp = client.post(
                "/api/v1/transactions/score",
                json={
                    "schema_version": "1.0",
                    "transaction_id": f"tx_conc_{idx:05d}",
                    "timestamp": (datetime(2026, 12, 2, 11, 0, tzinfo=timezone.utc) + timedelta(seconds=idx)).isoformat(),
                    "sender_account_token": f"acct_conc_s_{idx % 8}",
                    "receiver_account_token": f"acct_conc_r_{idx % 3}",
                    "amount": 9500.0 + idx * 100.0,
                    "currency": "INR",
                    "transaction_type": "UPI_P2P",
                    "payment_channel": "MOBILE_APP",
                    "beneficiary_age": 12,
                    "transaction_status": "COMPLETED",
                },
                headers=headers,
            )
            return resp.status_code, (time.perf_counter() - t0) * 1000.0

        t_conc0 = time.perf_counter()
        with ThreadPoolExecutor(max_workers=8) as pool:
            conc_out = list(pool.map(_worker, range(40)))
        conc_wall_s = time.perf_counter() - t_conc0
        conc_ok = sum(1 for code, _ in conc_out if code == 200)
        conc_lat = [lat for _, lat in conc_out]

    # 3. Streaming Event Ingestion Throughput (100 events via in-process pipeline: 90 valid, 5 dup, 5 invalid->DLQ)
    pipe = StreamingEventPipeline()
    t_stream0 = time.perf_counter()

    async def _run_stream():
        for i in range(90):
            await pipe.process_raw_transaction_event(
                tenant_id="tenant-india-bank-01",
                payload={
                    "schema_version": "1.0",
                    "transaction_id": f"tx_stream_bench_{i:04d}",
                    "timestamp": (datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc) + timedelta(seconds=i)).isoformat(),
                    "sender_account_token": f"acct_sb_s_{i % 10}",
                    "receiver_account_token": f"acct_sb_r_{i % 5}",
                    "amount": 4200.0 + i * 50.0,
                    "currency": "INR",
                    "transaction_type": "UPI_P2P",
                    "payment_channel": "MOBILE_APP",
                },
            )
        for i in range(5):
            await pipe.process_raw_transaction_event(
                tenant_id="tenant-india-bank-01",
                payload={
                    "schema_version": "1.0",
                    "transaction_id": f"tx_stream_bench_{i:04d}",
                    "timestamp": datetime(2026, 12, 3, 9, 0, tzinfo=timezone.utc).isoformat(),
                    "sender_account_token": "acct_sb_s_0",
                    "receiver_account_token": "acct_sb_r_0",
                    "amount": 4200.0,
                    "currency": "INR",
                    "transaction_type": "UPI_P2P",
                    "payment_channel": "MOBILE_APP",
                },
            )
        for i in range(5):
            await pipe.process_raw_transaction_event(
                tenant_id="tenant-india-bank-01",
                payload={"transaction_id": f"bad_{i}", "amount": -1.0},
            )

    asyncio.run(_run_stream())
    stream_wall_s = time.perf_counter() - t_stream0

    # 4. Batch ETL Processing Time (5,000 rows) & Evidently/KS Drift Execution
    df_5k = generate_banking_dataset(n_transactions=5000, seed=42)
    t_etl0 = time.perf_counter()
    etl_res = run_batch_feature_etl(domain="banking", df=df_5k)
    etl_s = time.perf_counter() - t_etl0

    t_drift0 = time.perf_counter()
    drift_res = run_drift_analysis(df_5k.iloc[:3000], df_5k.iloc[3000:], output_dir="monitoring/reports")
    drift_s = time.perf_counter() - t_drift0

    rss_end = _get_process_rss_mb()
    cpu_used = time.process_time() - cpu_start
    wall_used = time.perf_counter() - wall_start

    results["api_latency_ms"] = {
        "health_ready": _lat_stats(health_ms),
        "transactions_score": _lat_stats(score_ms),
        "cases_list_db_query": _lat_stats(cases_ms),
        "graph_network_traversal": _lat_stats(net_ms),
        "copilot_rag_chat": _lat_stats(copilot_ms),
    }
    results["concurrency_test"] = {
        "workers": 8,
        "requests": 40,
        "success_200": conc_ok,
        "errors": 40 - conc_ok,
        "wall_seconds": round(conc_wall_s, 3),
        "throughput_req_per_sec": round(40.0 / max(conc_wall_s, 1e-6), 2),
        "latency": _lat_stats(conc_lat),
    }
    results["streaming_pipeline_throughput"] = {
        "events_submitted": 100,
        "processed_valid": pipe.stats.processed,
        "duplicates_skipped": pipe.stats.duplicates_skipped,
        "dlq_routed": pipe.stats.dlq_count,
        "wall_seconds": round(stream_wall_s, 3),
        "events_per_sec": round(100.0 / max(stream_wall_s, 1e-6), 2),
    }
    results["batch_and_drift"] = {
        "etl_5000_rows_seconds": round(etl_s, 3),
        "etl_engine": etl_res["engine"],
        "drift_analysis_seconds": round(drift_s, 3),
        "evidently_html_generated": drift_res["evidently_report_generated"],
        "drifted_features": drift_res["drifted_features"],
    }
    results["resource_consumption"] = {
        "rss_start_mb": rss_start,
        "rss_end_mb": rss_end,
        "process_cpu_seconds": round(cpu_used, 2),
        "wall_seconds": round(wall_used, 2),
    }

    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    Path(output_path).write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    out = run_benchmarks()
    print(json.dumps(out, indent=2))
