"""Task 7 Regression Tests: Feature Provenance, Future-Event Graph Cutoff, Leakage, Calibration & Promotion Blocking."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pytest
from sklearn.isotonic import IsotonicRegression

from graph.store import GraphIntelligenceStore
from ml.evaluation.generator_and_validation_audit import generate_hard_overlapping_banking
from ml.evaluation.metrics import check_promotion_gate, tune_threshold_on_validation
from ml.evaluation.provenance import (
    ProvenanceClass,
    get_external_insurance_classification,
    validate_feature_provenance,
)
from ml.features.banking import BANKING_FEATURE_COLUMNS
from ml.features.insurance import INSURANCE_FEATURE_COLUMNS
from ml.features.lending import LENDING_FEATURE_COLUMNS
from ml.lending.credit_risk import CREDIT_DEFAULT_FEATURE_ALLOWLIST
from scripts.run_leakage_audit import audit_fraud_entity_overlap


def test_post_decision_protected_and_unknown_feature_rejection():
    schema_map = {
        col: get_external_insurance_classification(col)[0]
        for col in [
            "claim_amount", "claim_status", "approved_amount", "payout_amount",
            "claim_duration_days", "suspicious_documents", "inconsistent_statements",
            "identity_verified", "fraud_risk_score", "age", "gender",
        ]
    }
    assert validate_feature_provenance(["claim_amount"], schema_map) == ["claim_amount"]

    for unsafe in (
        "claim_status",
        "approved_amount",
        "payout_amount",
        "claim_duration_days",
        "suspicious_documents",
        "inconsistent_statements",
        "fraud_risk_score",
        "age",
        "gender",
        "unregistered_future_col",
    ):
        with pytest.raises(ValueError, match="Unsafe feature provenance rejected"):
            validate_feature_provenance(["claim_amount", unsafe], schema_map)

    # Conditional feature is blocked under strict mode and allowed only when explicitly automated
    with pytest.raises(ValueError, match="pre_decision_conditional"):
        validate_feature_provenance(["claim_amount", "identity_verified"], schema_map, allow_conditional=False)
    assert validate_feature_provenance(["claim_amount", "identity_verified"], schema_map, allow_conditional=True) == [
        "claim_amount",
        "identity_verified",
    ]


def test_graph_store_cutoff_ts_prevents_future_event_leakage():
    g = GraphIntelligenceStore()
    tid = "tenant-temporal-cutoff-test"
    t0 = datetime(2026, 9, 10, 10, 0, tzinfo=timezone.utc)
    t_past = t0 - timedelta(hours=2)
    t_future = t0 + timedelta(hours=3)

    # Ingest a FUTURE transaction (T+3h) and a PAST transaction (T-2h) out of order
    g.ingest_transaction(
        tenant_id=tid,
        transaction_id="tx_future_1",
        sender="acct_future_s",
        receiver="acct_target",
        amount=95000.0,
        timestamp=t_future,
        transaction_type="UPI_P2P",
        payment_channel="MOBILE_APP",
        device_token="dev_shared",
        ip_token="ip_shared",
        mirror_neo4j=False,
    )
    g.ingest_transaction(
        tenant_id=tid,
        transaction_id="tx_past_1",
        sender="acct_past_s",
        receiver="acct_target",
        amount=1200.0,
        timestamp=t_past,
        transaction_type="UPI_P2P",
        payment_channel="MOBILE_APP",
        device_token="dev_shared",
        ip_token="ip_shared",
        mirror_neo4j=False,
    )

    sig = g.get_banking_signals(
        tenant_id=tid,
        sender="acct_probe",
        receiver="acct_target",
        device_token="dev_shared",
        ip_token="ip_shared",
        cutoff_ts=t0,
    )
    # Only the T-2h event exists before T0; the T+3h event MUST be excluded
    assert sig["receiver_in_degree"] == 1
    assert sig["receiver_unique_senders"] == 1
    assert sig["shared_device_accounts"] == 1
    assert sig["shared_ip_accounts"] == 1


def test_hard_benchmark_has_zero_entity_overlap_and_no_label_derived_features():
    df_hard = generate_hard_overlapping_banking(n_transactions=800, seed=101)
    overlap = audit_fraud_entity_overlap(
        df_hard, "is_fraud_label", ["sender_account_token", "receiver_account_token", "device_token"]
    )
    for col, stats in overlap.items():
        assert stats["fraud_entity_overlap"] == 0, f"Overlap found in {col}"

    # Verify zero label-derived or string identifier columns exist in model feature schemas
    forbidden_cols = {
        "is_fraud_label", "is_duplicate_label", "is_anomaly_label", "fraud_pattern",
        "anomaly_pattern", "fraudStep", "fraud_risk_score", "claim_status",
        "approved_amount", "payout_amount", "sender_account_token", "receiver_account_token",
    }
    for feat_list in (
        BANKING_FEATURE_COLUMNS,
        INSURANCE_FEATURE_COLUMNS,
        LENDING_FEATURE_COLUMNS,
        CREDIT_DEFAULT_FEATURE_ALLOWLIST,
    ):
        assert not forbidden_cols.intersection(set(feat_list))


def test_validation_only_threshold_calibration_and_high_acc_gate_blocking():
    rng = np.random.default_rng(7)
    y_val = np.array([0] * 180 + [1] * 20)
    p_val = np.concatenate([rng.uniform(0.05, 0.35, 180), rng.uniform(0.55, 0.95, 20)])

    th = tune_threshold_on_validation(y_val, p_val)
    cal = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val)
    assert 0.20 <= th <= 0.85
    cal_preds = cal.predict(np.array([0.1, 0.8]))
    assert cal_preds[1] >= cal_preds[0]

    # High accuracy (0.967) with low recall (0.648) or F1 (0.781) MUST remain BLOCKED
    blocked, reasons = check_promotion_gate(
        {"accuracy": 0.9673, "precision": 0.9840, "recall": 0.6480, "f1_score": 0.7814}
    )
    assert blocked is False
    assert any("Recall" in r for r in reasons)
    assert any("F1-score" in r for r in reasons)
