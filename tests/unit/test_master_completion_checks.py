"""Master Completion Regression Tests: Security Guards, Health, Phase 2 Frozen Models & AMLSim GraphSAGE."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from backend.core.config import Settings
from ml.evaluation.metrics import check_promotion_gate
from tests.conftest import auth_headers


REPO_ROOT = Path(__file__).resolve().parent.parent.parent


def test_production_jwt_fail_closed_guard():
    bad = Settings(app_env="production")
    with pytest.raises(RuntimeError):
        bad.validate_runtime_security()

    demo_ok = Settings(app_env="production", allow_insecure_demo_secret=True)
    demo_ok.validate_runtime_security()

    vaulted_ok = Settings(app_env="production", jwt_secret_key="prod-vault-secret-key-with-high-entropy-99")
    vaulted_ok.validate_runtime_security()

    # Render postgres:// and postgresql:// URLs auto-normalize to psycopg v3
    pg1 = Settings(database_url="postgres://trustgraph:pw@host:5432/trustgraph")
    assert pg1.database_url == "postgresql+psycopg://trustgraph:pw@host:5432/trustgraph"
    pg2 = Settings(database_url="postgresql://trustgraph:pw@host:5432/trustgraph")
    assert pg2.database_url == "postgresql+psycopg://trustgraph:pw@host:5432/trustgraph"


def test_security_headers_health_ready_and_csv_upload_cap(client, monkeypatch):
    ready = client.get("/health/ready")
    assert ready.status_code == 200
    body = ready.json()
    assert body["status"] == "ready"
    assert body["database"] == "ok"
    assert body["model_artifacts"] >= 5
    assert body["graph_nodes"] >= 1

    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    ov = client.get("/api/v1/overview", headers=analyst_hdrs)
    assert ov.status_code == 200
    assert ov.headers.get("X-Content-Type-Options") == "nosniff"
    assert ov.headers.get("X-Frame-Options") == "DENY"
    assert ov.headers.get("Referrer-Policy") == "strict-origin-when-cross-origin"
    assert ov.headers.get("Cache-Control") == "no-store"

    # Verify upload cap enforcement returns 413 cleanly
    monkeypatch.setenv("MAX_CSV_UPLOAD_BYTES", "64")
    from backend.core.config import get_settings
    get_settings.cache_clear()
    try:
        oversized = ("transaction_id,amount\n" + ("tx_x,100\n" * 20)).encode("utf-8")
        res = client.post(
            "/api/v1/ingest/banking/csv",
            files={"file": ("big.csv", oversized, "text/csv")},
            headers=analyst_hdrs,
        )
        assert res.status_code == 413
    finally:
        monkeypatch.delenv("MAX_CSV_UPLOAD_BYTES", raising=False)
        get_settings.cache_clear()


def test_phase2_frozen_split_evaluation_and_honest_gates():
    eval_path = REPO_ROOT / "ml" / "artifacts" / "evaluation_summary_v2.0.0.json"
    assert eval_path.exists()
    data = json.loads(eval_path.read_text(encoding="utf-8"))
    expected_tasks = {
        "banking_fraud",
        "money_mule",
        "dormant_reactivation",
        "insurance_fraud",
        "duplicate_claims",
        "lending_anomaly",
        "hard_banking_fraud",
    }
    assert expected_tasks.issubset(set(data.keys()))
    for task, info in data.items():
        assert info["split_strategy"] == "phase1c_frozen_joint_entity_isolated_v1"
        hyb = info["comparisons"]["hybrid_graph_ml"]
        gate_ok, _ = check_promotion_gate(hyb)
        assert gate_ok == info["promotion_gate_passed"], f"Gate mismatch on {task}"
    # Verify dormant reactivation v2.0.0 resolved F1=0 failure cleanly
    assert data["dormant_reactivation"]["promotion_gate_passed"] is True
    assert data["dormant_reactivation"]["comparisons"]["hybrid_graph_ml"]["f1_score"] >= 0.80


def test_amlsim_graphsage_and_zero_shot_dormant_benchmarks():
    p = REPO_ROOT / "reports" / "leakage_audit" / "phase2_amlsim_dormant_summary.json"
    assert p.exists()
    rep = json.loads(p.read_text(encoding="utf-8"))
    zs = rep["zero_shot_dormant_reactivation"]
    assert zs["pure_lightgbm_zero_shot"]["metrics"]["recall"] == 0.0
    assert zs["rule_assisted_fusion_zero_shot"]["metrics"]["recall"] >= 0.80
    sage = rep["amlsim_graphsage"]["models"]["graphsage_2hop_calibrated_hybrid"]
    assert sage["accuracy"] > 0.85
    assert sage["precision"] >= 0.80
    assert sage["recall"] >= 0.80
    assert sage["f1_score"] >= 0.80


def test_sync_registry_from_summary_populates_models(client):
    from backend.core.database import SessionLocal
    from backend.domain.models import ModelRegistryRecord
    from ml.training.registry import sync_registry_from_summary

    db = SessionLocal()
    try:
        db.query(ModelRegistryRecord).delete()
        db.commit()
        created = sync_registry_from_summary(db)
        assert len(created) >= 5
        assert db.query(ModelRegistryRecord).count() >= 5
    finally:
        db.close()

    analyst_hdrs = auth_headers(client, "analyst@trustgraph.ai", "TrustGraph@Analyst1")
    res = client.get("/api/v1/models", headers=analyst_hdrs)
    assert res.status_code == 200
    assert len(res.json()["items"]) >= 5
