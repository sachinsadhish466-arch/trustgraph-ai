"""Phase 1B Regression Tests: Synthetic Data Generator Reconstruction & Entity Topology Integrity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)
from ml.evaluation.entity_isolation import (
    compute_joint_connected_components,
    split_by_joint_entity_components,
)
from ml.evaluation.generator_and_validation_audit import generate_hard_overlapping_banking
from scripts.run_leakage_audit import run_leakage_audit


DOMAIN_SPECS = [
    (
        "banking",
        lambda s: generate_banking_dataset(n_transactions=5000, seed=s),
        "is_fraud_label",
        "timestamp",
        [
            ("account", "sender_account_token"),
            ("account", "receiver_account_token"),
            ("device", "device_token"),
            ("ip", "ip_token"),
        ],
        ["sender_account_token", "receiver_account_token", "device_token", "ip_token", "merchant_token"],
        42,
    ),
    (
        "insurance",
        lambda s: generate_insurance_claims_dataset(n_claims=2600, seed=s),
        "is_fraud_label",
        "submission_date",
        [
            ("claimant", "claimant_token"),
            ("provider", "provider_token"),
            ("agent", "agent_token"),
            ("payment", "payment_account_token"),
        ],
        ["claimant_token", "policy_token", "provider_token", "agent_token", "payment_account_token", "supporting_document_hashes"],
        42,
    ),
    (
        "lending",
        lambda s: generate_lending_dataset(n_apps=2600, seed=s),
        "is_anomaly_label",
        "application_timestamp",
        [
            ("applicant", "applicant_token"),
            ("device", "device_token"),
            ("bank", "bank_account_token"),
            ("introducer", "introducer_token"),
        ],
        ["applicant_token", "device_token", "bank_account_token", "introducer_token", "document_hashes"],
        42,
    ),
    (
        "hard_overlapping_banking",
        lambda s: generate_hard_overlapping_banking(n_transactions=4000, seed=s),
        "is_fraud_label",
        "timestamp",
        [
            ("account", "sender_account_token"),
            ("account", "receiver_account_token"),
            ("device", "device_token"),
            ("ip", "ip_token"),
        ],
        ["sender_account_token", "receiver_account_token", "device_token", "ip_token"],
        101,
    ),
]


def test_1_reproducible_population_generation():
    for name, fn, _, _, _, _, seed in DOMAIN_SPECS:
        df1 = fn(seed)
        df2 = fn(seed)
        assert df1.shape == df2.shape, f"{name} shape mismatch across identical seeds"
        for col in df1.columns:
            assert df1[col].astype(str).tolist() == df2[col].astype(str).tolist(), f"{name}.{col} not deterministic"


def test_2_3_4_14_independent_populations_zero_overlap_and_no_giant_components():
    for name, fn, ycol, ts_col, ns, extra_cols, seed in DOMAIN_SPECS:
        df = fn(seed)
        res = split_by_joint_entity_components(
            df, entity_namespaces=ns, label_col=ycol, ts_col=ts_col, seed=42
        )
        assert res["status"] == "PASS", f"{name} failed Phase 1 isolation: {res['block_reasons']}"
        assert res["viable"] is True
        assert res["overlap_matrix"]["max_cross_partition_overlap"] == 0
        assert res["component_split_violations"] == 0
        # 14. No accidental global giant connected component (< 25% of dataset)
        assert res["largest_component_size"] < 0.25 * len(df), (
            f"{name} giant component detected: {res['largest_component_size']}/{len(df)}"
        )
        # Verify ALL entity columns including secondary tokens have zero cross-partition overlap
        parts = res["partitions"]
        for ecol in extra_cols:
            sets = {p: set(sub[ecol].dropna().astype(str)) for p, sub in parts.items()}
            assert len(sets["train"] & sets["val"]) == 0, f"{name}.{ecol} train/val overlap"
            assert len(sets["train"] & sets["test"]) == 0, f"{name}.{ecol} train/test overlap"
            assert len(sets["val"] & sets["test"]) == 0, f"{name}.{ecol} val/test overlap"


def test_5_6_realistic_shared_device_and_ip_relationships():
    for name, df_fn in (
        ("banking", lambda: generate_banking_dataset(5000, seed=42)),
        ("hard_overlapping_banking", lambda: generate_hard_overlapping_banking(4000, seed=101)),
    ):
        df = df_fn()
        leg = df[df["is_fraud_label"] == 0]
        dev_counts = leg["device_token"].value_counts()
        ip_counts = leg["ip_token"].value_counts()
        assert (dev_counts >= 2).sum() >= 100, f"{name}: too few shared legitimate devices"
        assert float(ip_counts.mean()) >= 3.0, f"{name}: unrealistic 1-to-1 IPs"
        assert int(dev_counts.max()) <= 100, f"{name}: global device pool collapse"

    loan = generate_lending_dataset(2600, seed=42)
    leg_loan = loan[loan["is_anomaly_label"] == 0]
    assert int((leg_loan["device_token"].value_counts() >= 2).sum()) >= 200


def test_7_8_9_overlapping_amounts_ages_and_no_single_feature_shortcut():
    bank = generate_banking_dataset(5000, seed=42)
    hard = generate_hard_overlapping_banking(4000, seed=101)
    ins = generate_insurance_claims_dataset(2600, seed=42)
    loan = generate_lending_dataset(2600, seed=42)

    # 7. Legitimate high-value transactions exist in every domain
    assert int((bank[bank["is_fraud_label"] == 0]["amount"] >= 50000.0).sum()) >= 300
    assert int((hard[hard["is_fraud_label"] == 0]["amount"] >= 50000.0).sum()) >= 400
    assert int((ins[ins["is_fraud_label"] == 0]["claim_amount"] >= 300000.0).sum()) >= 150
    assert int((loan[loan["is_anomaly_label"] == 0]["requested_amount"] >= 800000.0).sum()) >= 100

    # 8. Fraudulent low-value probing transactions exist in banking benchmarks
    assert int((bank[bank["is_fraud_label"] == 1]["amount"] <= 12000.0).sum()) >= 80
    assert int((hard[hard["is_fraud_label"] == 1]["amount"] <= 12000.0).sum()) >= 200

    # 9. Verify no single raw numeric/degree feature gives near-trivial separation (AUC < 0.88)
    for label_df, ycol, cols in [
        (bank, "is_fraud_label", ["amount", "beneficiary_age"]),
        (hard, "is_fraud_label", ["amount", "beneficiary_age"]),
        (ins, "is_fraud_label", ["claim_amount"]),
        (loan, "is_anomaly_label", ["requested_amount"]),
    ]:
        y = label_df[ycol].astype(int).to_numpy()
        for col in cols:
            auc = roc_auc_score(y, pd.to_numeric(label_df[col]))
            sym_auc = max(auc, 1.0 - auc)
            assert sym_auc < 0.88, f"Suspiciously dominant single feature {col}: AUC={sym_auc:.4f}"

    # Verify lending device_degree overlap (reconstructed fix for Phase 1B 0.9695 defect)
    loan_deg = loan["device_token"].map(loan.groupby("device_token").size())
    deg_auc = max(roc_auc_score(loan["is_anomaly_label"], loan_deg), 1.0 - roc_auc_score(loan["is_anomaly_label"], loan_deg))
    assert deg_auc < 0.80, f"Lending device_degree still trivially separable: AUC={deg_auc:.4f}"


def test_10_11_no_forbidden_investigation_or_protected_fields():
    forbidden = {
        "suspicious_documents",
        "inconsistent_statements",
        "identity_verified",
        "approved_amount",
        "payout_amount",
        "fraud_risk_score",
        "gender",
        "race",
        "religion",
        "caste",
        "marital_status",
        "nationality",
        "ethnicity",
    }
    for name, fn, ycol, _, _, _, seed in DOMAIN_SPECS:
        df = fn(seed)
        overlap = forbidden.intersection(set(df.columns))
        assert not overlap, f"{name} contains forbidden fields: {overlap}"
        assert set(df[ycol].unique()) == {0, 1}


def test_12_13_valid_class_distributions_and_independent_mixed_and_fraud_components():
    for name, fn, ycol, ts_col, ns, _, seed in DOMAIN_SPECS:
        df = fn(seed)
        _, comp_map, _ = compute_joint_connected_components(df, ns)
        y = df[ycol].astype(int).to_numpy()
        mixed = sum(1 for idxs in comp_map.values() if y[idxs].sum() > 0 and (len(idxs) - y[idxs].sum()) > 0)
        pure_fraud = sum(1 for idxs in comp_map.values() if y[idxs].sum() == len(idxs) and len(idxs) > 0)
        assert mixed >= 5, f"{name} lacks realistic mixed legit+fraud components: {mixed}"
        assert pure_fraud >= 3, f"{name} lacks independent fraud-ring components: {pure_fraud}"

        res = split_by_joint_entity_components(
            df, entity_namespaces=ns, label_col=ycol, ts_col=ts_col, seed=42
        )
        for p in ("train", "val", "test"):
            st = res["class_distribution"][p]
            assert st["pos"] >= 50, f"{name}.{p} positive samples too small: {st}"
            assert st["neg"] >= 200, f"{name}.{p} negative samples too small: {st}"
            assert 8.0 <= st["pos_pct"] <= 26.0, f"{name}.{p} skewed positive rate: {st}"


def test_15_chronological_validation_functionality_preserved(tmp_path):
    audit = run_leakage_audit(output_dir=str(tmp_path))
    for sec in ("banking_fraud_overlap", "insurance_fraud_overlap", "lending_anomaly_overlap"):
        for col, stats in audit[sec].items():
            assert stats["fraud_entity_overlap"] == 0, f"Chronological leakage detected in {sec}.{col}"
