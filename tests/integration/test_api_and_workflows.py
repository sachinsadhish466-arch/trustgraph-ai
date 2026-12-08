"""End-to-end integration tests covering Banking, Insurance, Lending, Streaming, Copilot, and MLOps."""

from datetime import datetime, timedelta, timezone

from tests.conftest import auth_headers


def test_workflow_a_banking_end_to_end(client):
    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    inv_hdrs = auth_headers(client, "investigator@trustgraph.ai", "TrustGraph@Investigator1")

    base_ts = datetime(2026, 11, 5, 2, 15, tzinfo=timezone.utc)
    # Generate rapid burst of suspicious transfers into a shared mule account
    last_resp = None
    for i in range(5):
        tx_payload = {
            "transaction_id": f"tx_e2e_burst_{i}",
            "timestamp": (base_ts + timedelta(minutes=i * 3)).isoformat(),
            "sender_account_token": f"acct_e2e_src_{i}",
            "receiver_account_token": "acct_e2e_mule_hub",
            "amount": 65000.0 + i * 2500.0,
            "currency": "INR",
            "transaction_type": "UPI_P2P",
            "payment_channel": "MOBILE_APP",
            "device_token": "dev_e2e_shared",
            "ip_token": "ip_e2e_shared",
            "beneficiary_age": 0,
            "transaction_status": "COMPLETED",
        }
        r = client.post(
            "/api/v1/transactions/score",
            json=tx_payload,
            headers={**analyst_hdrs, "Idempotency-Key": f"idem-e2e-{i}"},
        )
        assert r.status_code == 200, r.text
        last_resp = r.json()

        # Verify idempotency returns exact same assessment
        r_dup = client.post(
            "/api/v1/transactions/score",
            json=tx_payload,
            headers={**analyst_hdrs, "Idempotency-Key": f"idem-e2e-{i}"},
        )
        assert r_dup.status_code == 200
        assert r_dup.json()["assessment_id"] == last_resp["assessment_id"]

    assert last_resp["risk_score"] >= 50.0
    assert "top_shap_features" in last_resp["explanation"]
    assert len(last_resp["graph_risk_indicators"]) >= 1

    # Verify streaming ingestion & DLQ handling
    stream_ok = client.post(
        "/api/v1/transactions/events",
        json={
            "transaction_id": "tx_e2e_stream_01",
            "timestamp": (base_ts + timedelta(minutes=20)).isoformat(),
            "sender_account_token": "acct_e2e_mule_hub",
            "receiver_account_token": "acct_e2e_agg",
            "amount": 280000.0,
            "currency": "INR",
            "transaction_type": "IMPS",
            "payment_channel": "API_GATEWAY",
            "device_token": "dev_e2e_shared",
            "ip_token": "ip_e2e_shared",
            "beneficiary_age": 1,
            "transaction_status": "COMPLETED",
        },
        headers=analyst_hdrs,
    )
    assert stream_ok.status_code == 200
    assert stream_ok.json()["status"] == "PROCESSED"
    stream_assessment = stream_ok.json()["assessment"]
    case_id = stream_assessment["case_id"]
    assert case_id is not None

    # Invalid event routed to DLQ without crashing
    stream_bad = client.post(
        "/api/v1/transactions/events",
        json={"transaction_id": "tx_bad", "amount": -50},
        headers=analyst_hdrs,
    )
    assert stream_bad.status_code == 200
    assert stream_bad.json()["status"] == "DLQ"

    # Graph traversal API returns connected network
    net_resp = client.get("/api/v1/accounts/acct_e2e_mule_hub/network", headers=analyst_hdrs)
    assert net_resp.status_code == 200
    assert net_resp.json()["summary"]["node_count"] >= 6

    # Workflow C: Copilot grounded investigation + save to case
    copilot_resp = client.post(
        "/api/v1/copilot/chat",
        json={
            "question": "Summarize the money-mule and RBI compliance risk indicators for this case.",
            "case_id": case_id,
            "domain": "banking",
            "save_to_case": True,
        },
        headers=analyst_hdrs,
    )
    assert copilot_resp.status_code == 200, copilot_resp.text
    cp = copilot_resp.json()
    assert cp["requires_human_approval"] is True
    assert len(cp["policy_citations"]) >= 1
    assert cp["saved_note_id"] is not None

    # Senior investigator records formal review decision & audit trail
    rev_resp = client.post(
        f"/api/v1/cases/{case_id}/review",
        json={
            "disposition": "CONFIRMED_SUSPICIOUS_ACTIVITY",
            "rationale": "Confirmed multi-sender fan-in and rapid onward IMPS movement.",
            "case_status": "CLOSED_CONFIRMED_RISK",
        },
        headers=inv_hdrs,
    )
    assert rev_resp.status_code == 200, rev_resp.text
    assert rev_resp.json()["disposition"] == "CONFIRMED_SUSPICIOUS_ACTIVITY"

    # Verify audit trail recorded the review
    risk_hdrs = auth_headers(client, "riskmanager@trustgraph.ai", "TrustGraph@RiskMgr1")
    audit_resp = client.get("/api/v1/audit-logs", headers=risk_hdrs)
    assert audit_resp.status_code == 200
    actions = [a["action"] for a in audit_resp.json()["items"]]
    assert "CASE_REVIEW_RECORDED" in actions


def test_workflow_b_insurance_and_lending(client):
    inv_hdrs = auth_headers(client, "investigator@trustgraph.ai", "TrustGraph@Investigator1")
    base = datetime(2026, 11, 1, 9, 0, tzinfo=timezone.utc)

    # First claim sets document hash & shared payment account
    c1 = {
        "claim_id": "clm_e2e_001",
        "policy_token": "pol_e2e_01",
        "claimant_token": "clm_cust_e2e_1",
        "provider_token": "prov_e2e_susp",
        "agent_token": "agt_e2e_susp",
        "claim_type": "HEALTH_HOSPITALIZATION",
        "claim_amount": 290000.0,
        "policy_start_date": (base - timedelta(days=8)).isoformat(),
        "incident_date": (base - timedelta(days=2)).isoformat(),
        "submission_date": base.isoformat(),
        "payment_account_token": "pay_e2e_shared",
        "supporting_document_hashes": ["sha256_duplicate_invoice_e2e"],
        "claim_status": "SUBMITTED",
    }
    r1 = client.post("/api/v1/claims/score", json=c1, headers=inv_hdrs)
    assert r1.status_code == 200, r1.text

    # Second claim reuses same document hash & payment account shortly after policy start
    c2 = {
        **c1,
        "claim_id": "clm_e2e_002",
        "policy_token": "pol_e2e_02",
        "claimant_token": "clm_cust_e2e_2",
        "submission_date": (base + timedelta(hours=3)).isoformat(),
    }
    r2 = client.post("/api/v1/claims/score", json=c2, headers=inv_hdrs)
    assert r2.status_code == 200, r2.text
    data2 = r2.json()
    assert data2["risk_band"] in ("HIGH", "CRITICAL")
    assert data2["case_id"] is not None
    assert any(r["name"] == "DUPLICATE_DOCUMENT_HASH" for r in data2["matched_rules"])

    # Review insurance case
    rev = client.post(
        f"/api/v1/cases/{data2['case_id']}/review",
        json={
            "disposition": "CLAIM_REFER_TO_SIU",
            "rationale": "Duplicate document hash and shared payout account require SIU physical verification.",
            "case_status": "ESCALATED",
        },
        headers=inv_hdrs,
    )
    assert rev.status_code == 200

    # Lending application scoring
    loan_resp = client.post(
        "/api/v1/loan-applications/score",
        json={
            "application_id": "loan_e2e_001",
            "applicant_token": "app_cust_e2e_1",
            "loan_type": "PERSONAL_LOAN",
            "requested_amount": 420000.0,
            "income_band": "BAND_LOW",
            "application_timestamp": base.isoformat(),
            "device_token": "ldev_e2e_1",
            "bank_account_token": "lbank_e2e_1",
            "introducer_token": "intro_e2e_1",
            "document_hashes": ["sha256_kyc_e2e_1"],
        },
        headers=inv_hdrs,
    )
    assert loan_resp.status_code == 200, loan_resp.text
    assert 0.0 <= loan_resp.json()["risk_score"] <= 100.0


def test_csv_ingestion_and_model_registry(client):
    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    risk_hdrs = auth_headers(client, "riskmanager@trustgraph.ai", "TrustGraph@RiskMgr1")
    csv_body = (
        "transaction_id,timestamp,sender_account_token,receiver_account_token,amount,currency,"
        "transaction_type,payment_channel,device_token,ip_token,beneficiary_age,transaction_status\n"
        "tx_csv_001,2026-11-06T10:00:00+00:00,acct_0010,acct_0011,1500.0,INR,UPI_P2P,MOBILE_APP,dev_0010,ip_0010,90,COMPLETED\n"
        "tx_csv_bad,2026-11-06T10:05:00+00:00,acct_0010,acct_0010,-50.0,INR,UPI_P2P,MOBILE_APP,dev_0010,ip_0010,0,COMPLETED\n"
    )
    resp = client.post(
        "/api/v1/ingest/banking/csv",
        files={"file": ("batch.csv", csv_body.encode("utf-8"), "text/csv")},
        headers=analyst_hdrs,
    )
    assert resp.status_code == 200, resp.text
    dq = resp.json()
    assert dq["total_records"] == 2
    assert dq["valid_count"] == 1
    assert dq["schema_violations"] == 1

    # Check models & metrics endpoints
    models_resp = client.get("/api/v1/models", headers=risk_hdrs)
    assert models_resp.status_code == 200
    items = models_resp.json()["items"]
    assert len(items) >= 5
    perf_resp = client.get(f"/api/v1/models/{items[0]['model_id']}/performance", headers=risk_hdrs)
    assert perf_resp.status_code == 200
    assert "comparisons" in perf_resp.json()["evaluation"]

    # Health & Prometheus endpoints
    assert client.get("/health/live").status_code == 200
    assert client.get("/health/ready").status_code == 200
    assert client.get("/metrics").status_code == 200

    # Verify graph communities & account intelligence endpoints
    comm_resp = client.get("/api/v1/graph/communities", headers=analyst_hdrs)
    assert comm_resp.status_code == 200
    assert "top_pagerank" in comm_resp.json()

    acct_intel = client.get("/api/v1/accounts/acct_0485/intelligence", headers=analyst_hdrs)
    assert acct_intel.status_code == 200
    assert "node2vec_similar_accounts" in acct_intel.json()

    # Verify claims network endpoint
    clm_net = client.get("/api/v1/claims/clm_e2e_002/network", headers=analyst_hdrs)
    assert clm_net.status_code == 200
    assert clm_net.json()["summary"]["node_count"] >= 1


def test_model_promotion_gate_and_rollback(client):
    from backend.core.database import SessionLocal
    from backend.domain.models import ModelRegistryRecord

    risk_hdrs = auth_headers(client, "riskmanager@trustgraph.ai", "TrustGraph@RiskMgr1")
    db = SessionLocal()
    try:
        # Insert a blocked candidate (failed >85% gate) and a passing older version
        blocked = ModelRegistryRecord(
            domain="banking",
            model_name="banking_fraud",
            algorithm="TestCandidate",
            version="v0.0.1-failed",
            stage="REJECTED",
            metrics={"comparisons": {"hybrid_graph_ml": {"accuracy": 0.72}}},
            artifact_path="ml/artifacts/nonexistent.joblib",
            promotion_gate_passed=False,
        )
        passing_v2 = ModelRegistryRecord(
            domain="banking",
            model_name="banking_fraud",
            algorithm="Hybrid",
            version="v1.0.1-candidate",
            stage="STAGING",
            metrics={"comparisons": {"hybrid_graph_ml": {"accuracy": 0.95}}},
            artifact_path="ml/artifacts/banking_fraud_v1.0.0.joblib",
            promotion_gate_passed=True,
        )
        db.add_all([blocked, passing_v2])
        db.commit()
        db.refresh(blocked)
        db.refresh(passing_v2)
        blocked_id, pass_id = blocked.model_id, passing_v2.model_id
    finally:
        db.close()

    # Promotion of failing model must be blocked (400)
    r_block = client.post(
        f"/api/v1/models/{blocked_id}/promote",
        json={"stage": "APPROVED", "reason": "Test blocked gate"},
        headers=risk_hdrs,
    )
    assert r_block.status_code == 400

    # Promote passing candidate -> archives previous version and records rollback_from_version
    r_ok = client.post(
        f"/api/v1/models/{pass_id}/promote",
        json={"stage": "APPROVED", "reason": "Promote validated candidate"},
        headers=risk_hdrs,
    )
    assert r_ok.status_code == 200
    assert r_ok.json()["stage"] == "APPROVED"
    assert r_ok.json()["rollback_from_version"] is not None
