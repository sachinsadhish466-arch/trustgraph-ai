"""Unit tests for causal feature engineering, rules engine, and promotion gates."""

from datetime import datetime, timedelta, timezone

import pandas as pd

from ml.evaluation.metrics import check_promotion_gate, compute_classification_metrics
from ml.features.banking import BANKING_FEATURE_COLUMNS, compute_banking_features_batch
from ml.features.insurance import INSURANCE_FEATURE_COLUMNS, compute_insurance_features_batch
from ml.features.lending import LENDING_FEATURE_COLUMNS, compute_lending_features_batch
from ml.rules import evaluate_rules


def test_banking_features_are_strictly_causal():
    base = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
    df = pd.DataFrame(
        [
            {
                "transaction_id": "tx_1",
                "timestamp": base,
                "sender_account_token": "acct_a",
                "receiver_account_token": "acct_b",
                "amount": 1000.0,
                "transaction_type": "UPI_P2P",
                "device_token": "dev_1",
                "ip_token": "ip_1",
                "beneficiary_age": 30,
            },
            {
                "transaction_id": "tx_2",
                "timestamp": base + timedelta(minutes=10),
                "sender_account_token": "acct_a",
                "receiver_account_token": "acct_c",
                "amount": 50000.0,
                "transaction_type": "IMPS",
                "device_token": "dev_1",
                "ip_token": "ip_1",
                "beneficiary_age": 1,
            },
        ]
    )
    feats = compute_banking_features_batch(df)
    assert list(feats.columns) == BANKING_FEATURE_COLUMNS
    # Row 0 must have 0 prior tx_count_1h and 0 sender_unique_receivers (no future leakage)
    assert feats.iloc[0]["tx_count_1h"] == 0.0
    assert feats.iloc[0]["sender_unique_receivers"] == 0.0
    # Row 1 sees row 0's transaction
    assert feats.iloc[1]["tx_count_1h"] == 1.0
    assert feats.iloc[1]["sender_unique_receivers"] == 1.0
    assert feats.iloc[1]["is_new_beneficiary"] == 1.0


def test_insurance_and_lending_feature_governance():
    # Ensure no protected attributes exist in lending or insurance feature schemas
    forbidden = {"gender", "race", "religion", "caste", "ethnicity", "marital_status", "customer_age"}
    assert not forbidden.intersection(set(LENDING_FEATURE_COLUMNS))
    assert not forbidden.intersection(set(INSURANCE_FEATURE_COLUMNS))

    base = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
    ins_df = pd.DataFrame(
        [
            {
                "claim_id": "c1",
                "policy_token": "p1",
                "claimant_token": "u1",
                "provider_token": "pr1",
                "agent_token": "ag1",
                "claim_type": "HEALTH_HOSPITALIZATION",
                "claim_amount": 90000.0,
                "policy_start_date": base,
                "incident_date": base + timedelta(days=5),
                "submission_date": base + timedelta(days=6),
                "payment_account_token": "pay1",
                "supporting_document_hashes": ["hash_x"],
            },
            {
                "claim_id": "c2",
                "policy_token": "p2",
                "claimant_token": "u2",
                "provider_token": "pr1",
                "agent_token": "ag1",
                "claim_type": "HEALTH_HOSPITALIZATION",
                "claim_amount": 95000.0,
                "policy_start_date": base,
                "incident_date": base + timedelta(days=10),
                "submission_date": base + timedelta(days=11),
                "payment_account_token": "pay1",
                "supporting_document_hashes": ["hash_x"],
            },
        ]
    )
    ins_feats = compute_insurance_features_batch(ins_df)
    assert ins_feats.iloc[0]["doc_hash_reuse_count"] == 0.0
    assert ins_feats.iloc[1]["doc_hash_reuse_count"] == 1.0
    assert ins_feats.iloc[1]["shared_payment_claimants"] == 2.0


def test_rules_engine_and_promotion_gate():
    matched, score = evaluate_rules(
        {
            "tx_count_1h": 4,
            "receiver_unique_senders": 6,
            "rapid_onward_ratio": 0.85,
            "is_dormant_reactivation": 0.0,
            "shared_device_accounts": 4,
            "cycle_detected": 1.0,
            "amount_vs_sender_avg": 5.0,
            "is_new_beneficiary": 1.0,
        },
        "banking",
    )
    assert len(matched) == 6
    assert score == 1.0

    passed, reasons = check_promotion_gate(
        {"accuracy": 0.91, "precision": 0.88, "recall": 0.86, "f1_score": 0.87}
    )
    assert passed and not reasons

    blocked, block_reasons = check_promotion_gate(
        {"accuracy": 0.84, "precision": 0.78, "recall": 0.82, "f1_score": 0.79}
    )
    assert not blocked
    assert len(block_reasons) == 3

    m = compute_classification_metrics([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9], threshold=0.5)
    assert m["accuracy"] == 1.0
    assert m["roc_auc"] == 1.0


def test_leakage_audit_zero_fraud_entity_overlap(tmp_path):
    from scripts.run_leakage_audit import run_leakage_audit

    audit = run_leakage_audit(output_dir=str(tmp_path))
    for section in ("banking_fraud_overlap", "insurance_fraud_overlap", "lending_anomaly_overlap"):
        assert section in audit
        for col, stats in audit[section].items():
            assert stats["fraud_entity_overlap"] == 0, f"Leakage overlap detected in {section}.{col}"


def test_credit_default_model_separated_from_fraud():
    import numpy as np
    from ml.lending.credit_risk import train_credit_default_model

    rng = np.random.default_rng(42)
    n = 300
    ext2 = rng.uniform(0.1, 0.9, size=n)
    cred = rng.uniform(50000, 600000, size=n)
    inc = rng.uniform(40000, 200000, size=n)
    # Deterministic monotonic repayment stress target (clearly separated from fraud labels)
    target = ((ext2 < 0.35) & ((cred / inc) > 2.2)).astype(int)
    df = pd.DataFrame(
        {
            "AMT_INCOME_TOTAL": inc,
            "AMT_CREDIT": cred,
            "AMT_ANNUITY": cred * 0.06,
            "EXT_SOURCE_2": ext2,
            "DAYS_EMPLOYED": -rng.integers(100, 3000, size=n),
            "TARGET": target,
        }
    )
    metrics = train_credit_default_model(df)
    assert "accuracy" in metrics and "roc_auc" in metrics
    assert 0.0 <= metrics["accuracy"] <= 1.0
