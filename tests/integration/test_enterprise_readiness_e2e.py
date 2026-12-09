"""Section 3 & 6 Enterprise E2E, Negative/Recovery, DLQ, MLOps Gate, and Audit Trail Integration Tests."""

import asyncio
from datetime import datetime, timedelta, timezone

from backend.security.rate_limit import reset_rate_limiter
from streaming.pipeline import StreamingEventPipeline


def _login(client, email: str, password: str) -> str:
    res = client.post("/api/v1/auth/login", json={"email": email, "password": password})
    assert res.status_code == 200, res.text
    return res.json()["access_token"]


def test_enterprise_full_e2e_investigation_lifecycle(client):
    reset_rate_limiter(500)
    # 1. Authenticate senior investigator & auditor
    inv_tok = _login(client, "investigator@trustgraph.ai", "TrustGraph@Investigator1")
    aud_tok = _login(client, "auditor@trustgraph.ai", "TrustGraph@Auditor1")
    inv_h = {"Authorization": f"Bearer {inv_tok}"}
    aud_h = {"Authorization": f"Bearer {aud_tok}"}

    # 2. Submit a fan-in burst + suspicious transaction -> score & auto-generate fraud alert/case
    base_ts = datetime(2026, 12, 1, 2, 15, tzinfo=timezone.utc)
    hub_acct = "acct_e2e_mule_hub_99"
    for idx in range(5):
        payload = {
            "schema_version": "1.0",
            "transaction_id": f"tx_e2e_burst_{idx}",
            "timestamp": (base_ts + timedelta(minutes=idx * 2)).isoformat(),
            "sender_account_token": f"acct_e2e_victim_{idx}",
            "receiver_account_token": hub_acct,
            "amount": 68000.0 + idx * 1500.0,
            "currency": "INR",
            "transaction_type": "UPI_P2P",
            "payment_channel": "MOBILE_APP",
            "device_token": "dev_e2e_shared_ring",
            "ip_token": "ip_e2e_shared_ring",
            "beneficiary_age": 1,
            "transaction_status": "COMPLETED",
        }
        r = client.post("/api/v1/transactions/score", json=payload, headers=inv_h)
        assert r.status_code == 200, r.text

    # Trigger high-risk onward transfer from hub account
    final_tx = {
        "schema_version": "1.0",
        "transaction_id": "tx_e2e_final_onward",
        "timestamp": (base_ts + timedelta(minutes=12)).isoformat(),
        "sender_account_token": hub_acct,
        "receiver_account_token": "acct_e2e_agg_exit",
        "amount": 295000.0,
        "currency": "INR",
        "transaction_type": "IMPS",
        "payment_channel": "API_GATEWAY",
        "device_token": "dev_e2e_shared_ring",
        "ip_token": "ip_e2e_shared_ring",
        "beneficiary_age": 1,
        "transaction_status": "COMPLETED",
    }
    res_score = client.post(
        "/api/v1/transactions/score",
        json=final_tx,
        headers={**inv_h, "Idempotency-Key": "e2e-idem-final-001"},
    )
    assert res_score.status_code == 200, res_score.text
    scored = res_score.json()
    assert 0 <= scored["risk_score"] <= 100
    assert scored["assessment_id"]
    assert isinstance(scored["explanation"], dict)

    # Verify idempotency replay returns identical assessment without duplicate charge/case
    replay = client.post(
        "/api/v1/transactions/score",
        json=final_tx,
        headers={**inv_h, "Idempotency-Key": "e2e-idem-final-001"},
    )
    assert replay.status_code == 200
    assert replay.json()["assessment_id"] == scored["assessment_id"]

    # 3. Investigate suspicious network & community centrality
    net_res = client.get(f"/api/v1/accounts/{hub_acct}/network?depth=2&limit=50", headers=inv_h)
    assert net_res.status_code == 200, net_res.text
    net = net_res.json()
    assert net["summary"]["node_count"] >= 6

    comm_res = client.get("/api/v1/graph/communities", headers=inv_h)
    assert comm_res.status_code == 200

    # 4. Ensure a HIGH/CRITICAL case exists or retrieve created case
    cases_res = client.get("/api/v1/cases?domain=banking", headers=inv_h)
    assert cases_res.status_code == 200
    case_id = scored.get("case_id") or cases_res.json()["items"][0]["case_id"]

    # 5. Query Agentic Copilot (RAG + DB + Graph) attached to case
    cop_res = client.post(
        "/api/v1/copilot/chat",
        json={
            "question": "Summarize the FIU-IND STR criteria and graph evidence for this mule hub case.",
            "case_id": case_id,
            "domain": "banking",
            "entity_id": hub_acct,
        },
        headers=inv_h,
    )
    assert cop_res.status_code == 200, cop_res.text
    cop = cop_res.json()
    assert cop["requires_human_approval"] is True
    assert len(cop["policy_citations"]) >= 1
    assert "search_policy_documents" in cop["tools_invoked"]

    # 6. Add investigator note & record formal human review disposition
    note_res = client.post(
        f"/api/v1/cases/{case_id}/notes",
        json={"content": "Verified rapid pass-through cluster and FIU-IND indicators.", "note_type": "NOTE"},
        headers=inv_h,
    )
    assert note_res.status_code == 200

    # Negative RBAC test: Auditor MUST NOT be allowed to sign off case review
    aud_deny = client.post(
        f"/api/v1/cases/{case_id}/review",
        json={"disposition": "ESCALATE_TO_COMPLIANCE", "case_status": "ESCALATED", "rationale": "Auditor cannot review"},
        headers=aud_h,
    )
    assert aud_deny.status_code == 403

    # Senior investigator signs off review
    rev_res = client.post(
        f"/api/v1/cases/{case_id}/review",
        json={
            "disposition": "ESCALATE_TO_COMPLIANCE",
            "case_status": "ESCALATED",
            "rationale": "Confirmed multi-sender mule hub with rapid IMPS exit; escalating for compliance STR filing.",
        },
        headers=inv_h,
    )
    assert rev_res.status_code == 200, rev_res.text
    assert rev_res.json()["status"] == "ESCALATED"

    # 7. Verify append-only audit logs record the full chain
    audit_res = client.get("/api/v1/audit-logs?limit=40", headers=aud_h)
    assert audit_res.status_code == 200
    actions = {item["action"] for item in audit_res.json()["items"]}
    assert "USER_LOGIN" in actions
    assert "COPILOT_QUERY" in actions
    assert "CASE_NOTE_ADDED" in actions
    assert "CASE_REVIEW_RECORDED" in actions


def test_negative_inputs_tampered_jwt_and_dlq_recovery(client):
    reset_rate_limiter(500)
    analyst_tok = _login(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    h = {"Authorization": f"Bearer {analyst_tok}"}

    # 1. Tampered JWT signature rejected
    bad_tok = analyst_tok[:-4] + "XXXX"
    assert client.get("/api/v1/cases", headers={"Authorization": f"Bearer {bad_tok}"}).status_code == 401

    # 2. Invalid domain CSV upload rejected cleanly (400)
    bad_csv = client.post(
        "/api/v1/ingest/crypto/csv",
        files={"file": ("test.csv", b"col1,col2\na,b\n", "text/csv")},
        headers=h,
    )
    assert bad_csv.status_code == 400

    # 3. Same-account self-transfer blocked by Pydantic validator (422)
    self_tx = {
        "schema_version": "1.0",
        "transaction_id": "tx_self_fail_01",
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "sender_account_token": "acct_same_01",
        "receiver_account_token": "acct_same_01",
        "amount": 5000.0,
        "currency": "INR",
        "transaction_type": "UPI_P2P",
        "payment_channel": "MOBILE_APP",
    }
    assert client.post("/api/v1/transactions/score", json=self_tx, headers=h).status_code == 422

    # 4. Streaming DLQ capture on invalid payload followed by clean recovery on valid event
    pipe = StreamingEventPipeline()
    bad_out = asyncio.run(
        pipe.process_raw_transaction_event(
            tenant_id="tenant-india-bank-01",
            payload={"transaction_id": "bad_evt", "amount": -50.0},
        )
    )
    assert bad_out["status"] == "DLQ"
    assert pipe.stats.dlq_count == 1

    valid_out = asyncio.run(
        pipe.process_raw_transaction_event(
            tenant_id="tenant-india-bank-01",
            payload={
                "schema_version": "1.0",
                "transaction_id": "tx_dlq_recover_01",
                "timestamp": datetime.now(timezone.utc).isoformat(),
                "sender_account_token": "acct_dlq_rec_s",
                "receiver_account_token": "acct_dlq_rec_r",
                "amount": 2500.0,
                "currency": "INR",
                "transaction_type": "UPI_P2P",
                "payment_channel": "MOBILE_APP",
            },
        )
    )
    assert valid_out["status"] == "PROCESSED"
    assert pipe.stats.processed == 1
