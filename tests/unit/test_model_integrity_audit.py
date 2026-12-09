"""Section 8 Independent Model Integrity Regression Tests."""

import numpy as np
import pandas as pd
import pytest
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression

from ml.evaluation.metrics import (
    check_promotion_gate,
    compute_classification_metrics,
    tune_threshold_on_validation,
)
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


def test_positive_class_probability_roc_auc_f1_consistency_and_dormant_cutoff_effect():
    """Verify proba[:, 1] aligns with positive class 1 and explain why ROC-AUC~1.0 yields F1=0 when probs < threshold."""
    X_tr = pd.DataFrame({"feat": [0.0, 0.1, 0.2, 0.8, 0.9, 1.0] * 10})
    y_tr = np.array([0, 0, 0, 1, 1, 1] * 10)
    clf = LogisticRegression(random_state=42).fit(X_tr, y_tr)
    assert list(clf.classes_) == [0, 1]

    # Simulate an unseen fraud typology where positives score strictly above negatives
    # (0.10..0.18 > 0.01..0.05 -> ROC-AUC == 1.0) yet all remain below validation threshold 0.25
    y_te = np.array([0] * 40 + [1] * 10)
    p_te = np.concatenate([np.linspace(0.01, 0.05, 40), np.linspace(0.10, 0.18, 10)])
    m = compute_classification_metrics(y_te, p_te, threshold=0.25)

    assert m["roc_auc"] == 1.0
    assert m["pr_auc"] == 1.0
    assert m["confusion_matrix"] == {"tn": 40, "fp": 0, "fn": 10, "tp": 0}
    assert m["precision"] == 0.0
    assert m["recall"] == 0.0
    assert m["f1_score"] == 0.0
    blocked, _ = check_promotion_gate(m)
    assert blocked is False


def test_network_overlap_detector_catches_shared_hub_leakage():
    """Verify audit_fraud_entity_overlap detects fraud hubs crossing chronological splits."""
    rows = []
    # Train (first 60%) & Test (last 20%) share the same fraud receiver hub 'hub_leak_1'
    for i in range(100):
        is_f = 1 if i in (10, 11, 85, 86) else 0
        rec = "hub_leak_1" if is_f else f"legit_r_{i}"
        rows.append({
            "sender_account_token": f"s_{i}",
            "receiver_account_token": rec,
            "device_token": f"d_{i}",
            "is_fraud_label": is_f,
        })
    df = pd.DataFrame(rows)
    res = audit_fraud_entity_overlap(df, "is_fraud_label", ["sender_account_token", "receiver_account_token", "device_token"])
    assert res["sender_account_token"]["fraud_entity_overlap"] == 0
    assert res["receiver_account_token"]["fraud_entity_overlap"] == 1


def test_test_set_immutability_during_threshold_and_calibration():
    """Confirm threshold tuning & calibration depend strictly on validation data, never test labels."""
    rng = np.random.default_rng(123)
    y_val = np.array([0] * 100 + [1] * 25)
    p_val = np.concatenate([rng.uniform(0.05, 0.30, 100), rng.uniform(0.60, 0.95, 25)])
    p_test = rng.uniform(0.0, 1.0, 50)

    # Validation-only fit
    th1 = tune_threshold_on_validation(y_val, p_val)
    cal1 = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val).predict(p_test)

    # Mutated/flipped test labels are never passed to threshold/calibration
    y_test_a = np.zeros(50, dtype=int)
    y_test_b = np.ones(50, dtype=int)
    _ = compute_classification_metrics(y_test_a, cal1, threshold=th1)
    _ = compute_classification_metrics(y_test_b, cal1, threshold=th1)

    th2 = tune_threshold_on_validation(y_val, p_val)
    cal2 = IsotonicRegression(out_of_bounds="clip").fit(p_val, y_val).predict(p_test)
    assert th1 == th2
    assert np.allclose(cal1, cal2)


def test_investigation_capacity_math_precision_and_recall_at_k():
    """Verify exact Recall@Capacity and Precision@K arithmetic."""
    # 100 samples, 20 positives; top 10% (k=10) contains 8 positives -> P@10=0.80, Recall@Cap=8/20=0.40
    y_true = np.array([1] * 8 + [0] * 2 + [1] * 12 + [0] * 78)
    y_prob = np.concatenate([
        np.linspace(0.99, 0.90, 10),
        np.linspace(0.50, 0.01, 90),
    ])
    m = compute_classification_metrics(y_true, y_prob, threshold=0.60, capacity_fraction=0.10)
    assert m["precision_at_k"] == 0.8
    assert m["recall_at_capacity"] == 0.4


def test_all_internal_and_external_provenance_guards():
    """Verify all internal schemas contain zero post-decision/protected fields and reject unsafe external ones."""
    bad = {"claim_status", "approved_amount", "payout_amount", "claim_duration_days", "fraud_risk_score", "suspicious_documents", "inconsistent_statements", "age", "gender", "marital_status"}
    for flist in (BANKING_FEATURE_COLUMNS, INSURANCE_FEATURE_COLUMNS, LENDING_FEATURE_COLUMNS, CREDIT_DEFAULT_FEATURE_ALLOWLIST):
        assert not bad.intersection(set(flist))

    ext_map = {col: get_external_insurance_classification(col)[0] for col in bad | {"claim_amount", "identity_verified"}}
    with pytest.raises(ValueError):
        validate_feature_provenance(["claim_amount", "suspicious_documents"], ext_map, allow_conditional=True)
    assert validate_feature_provenance(["claim_amount", "identity_verified"], ext_map, allow_conditional=True) == ["claim_amount", "identity_verified"]
