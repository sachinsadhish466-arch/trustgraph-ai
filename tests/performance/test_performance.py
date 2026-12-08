"""Reproducible latency and throughput performance benchmarks."""

from datetime import datetime, timedelta, timezone
import time

from tests.conftest import auth_headers


def test_scoring_graph_and_rag_latency_benchmarks(client):
    hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    base_ts = datetime(2026, 11, 10, 12, 0, tzinfo=timezone.utc)

    # 1. Sequential scoring latency across 15 transactions
    latencies_ms: list[float] = []
    for i in range(15):
        t0 = time.perf_counter()
        resp = client.post(
            "/api/v1/transactions/score",
            json={
                "transaction_id": f"tx_perf_{i}",
                "timestamp": (base_ts + timedelta(seconds=i * 15)).isoformat(),
                "sender_account_token": f"acct_perf_s_{i % 5}",
                "receiver_account_token": "acct_perf_r_1",
                "amount": 3200.0 + i * 100.0,
                "currency": "INR",
                "transaction_type": "UPI_P2P",
                "payment_channel": "MOBILE_APP",
                "device_token": "dev_perf_1",
                "ip_token": "ip_perf_1",
                "beneficiary_age": 30,
                "transaction_status": "COMPLETED",
            },
            headers=hdrs,
        )
        assert resp.status_code == 200
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_score_ms = sum(latencies_ms) / len(latencies_ms)
    assert avg_score_ms < 500.0  # Sub-500ms per scoring call including DB+SHAP+Graph

    # 2. Graph traversal latency
    t0 = time.perf_counter()
    g_resp = client.get("/api/v1/accounts/acct_perf_r_1/network", headers=hdrs)
    graph_ms = (time.perf_counter() - t0) * 1000.0
    assert g_resp.status_code == 200
    assert graph_ms < 250.0

    # 3. RAG knowledge base & Copilot response latency
    t0 = time.perf_counter()
    rag_resp = client.get("/api/v1/knowledge-base?q=money+mule+velocity+rbi", headers=hdrs)
    rag_ms = (time.perf_counter() - t0) * 1000.0
    assert rag_resp.status_code == 200
    assert rag_ms < 250.0
