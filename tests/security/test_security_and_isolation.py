"""Security tests: authentication, RBAC enforcement, tenant isolation, PII masking, and rate limiting."""

from backend.core.logging import mask_sensitive_text
from backend.security.rate_limit import reset_rate_limiter
from tests.conftest import auth_headers


def test_unauthenticated_access_rejected(client):
    assert client.get("/api/v1/cases").status_code == 401
    assert client.get("/api/v1/overview").status_code == 401
    assert client.get("/api/v1/audit-logs").status_code == 401


def test_rbac_privilege_escalation_blocked(client):
    auditor_hdrs = auth_headers(client, "auditor@trustgraph.ai", "TrustGraph@Auditor1")
    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")

    # Auditor is read-only: cannot score, write notes, review cases, or manage users
    assert client.post("/api/v1/cases/case_fake/notes", json={"content": "hi"}, headers=auditor_hdrs).status_code == 403
    assert client.get("/api/v1/users", headers=auditor_hdrs).status_code == 403

    # Analyst cannot finalize case review or manage users or promote models
    assert (
        client.post(
            "/api/v1/cases/case_fake/review",
            json={
                "disposition": "FALSE_POSITIVE_CLEARED",
                "rationale": "Attempting unauthorized review",
                "case_status": "CLOSED_FALSE_POSITIVE",
            },
            headers=analyst_hdrs,
        ).status_code
        == 403
    )
    assert client.get("/api/v1/users", headers=analyst_hdrs).status_code == 403


def test_cross_tenant_isolation(client):
    tenant1_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    tenant2_hdrs = auth_headers(client, "tenant2@trustgraph.ai", "TrustGraph@Tenant2")

    # Tenant 2 cannot spoof X-Tenant-ID header for Tenant 1
    spoof = client.get(
        "/api/v1/overview",
        headers={**tenant2_hdrs, "X-Tenant-ID": "tenant-india-bank-01"},
    )
    assert spoof.status_code == 403

    # Tenant 2 sees zero transactions/cases from Tenant 1
    ov2 = client.get("/api/v1/overview", headers=tenant2_hdrs)
    assert ov2.status_code == 200
    assert ov2.json()["totals"]["bank_transactions"] == 0

    ov1 = client.get("/api/v1/overview", headers=tenant1_hdrs)
    assert ov1.status_code == 200
    assert ov1.json()["totals"]["bank_transactions"] > 0


def test_raw_credential_rejection_and_log_masking(client):
    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")

    # Submitting a raw 16-digit card number or PAN in token fields must be rejected (422)
    bad = client.post(
        "/api/v1/transactions/score",
        json={
            "transaction_id": "tx_raw_pii_test",
            "timestamp": "2026-11-05T10:00:00Z",
            "sender_account_token": "4111111111111111",
            "receiver_account_token": "acct_0002",
            "amount": 5000.0,
            "currency": "INR",
            "transaction_type": "CARD_ECOM",
            "payment_channel": "WEB_PORTAL",
        },
        headers=analyst_hdrs,
    )
    assert bad.status_code == 422

    # Log masking strips raw PAN, card, email, and bearer tokens
    masked = mask_sensitive_text("User john@example.com PAN ABCDE1234F card 4111222233334444 Bearer secret.jwt.token")
    assert "john@example.com" not in masked
    assert "ABCDE1234F" not in masked
    assert "4111222233334444" not in masked
    assert "secret.jwt.token" not in masked


def test_rate_limiting(client):
    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    reset_rate_limiter(5)
    try:
        statuses = [client.get("/api/v1/auth/me", headers=analyst_hdrs).status_code for _ in range(7)]
        assert 429 in statuses
    finally:
        reset_rate_limiter(2000)
