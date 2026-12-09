"""Phase 1 Independent Joint Entity Isolation Audit & Impact Measurement Runner."""

import json
from pathlib import Path
from typing import Any

from sklearn.model_selection import GroupShuffleSplit

from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)
from ml.evaluation.entity_isolation import compute_overlap_matrix, split_by_joint_entity_components
from ml.evaluation.generator_and_validation_audit import generate_hard_overlapping_banking
from scripts.run_leakage_audit import run_leakage_audit


def _measure_before_sender_only(df, ycol: str, group_col: str, all_cols: list[str], cross_ns: list[tuple[str, str]]) -> dict[str, Any]:
    gss1 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    trva_i, te_i = next(gss1.split(df, df[ycol], groups=df[group_col]))
    trva, te = df.iloc[trva_i], df.iloc[te_i]
    gss2 = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=42)
    tr_i, va_i = next(gss2.split(trva, trva[ycol], groups=trva[group_col]))
    parts = {"train": trva.iloc[tr_i], "val": trva.iloc[va_i], "test": te}

    dist = {
        p: {
            "total": len(sub),
            "pos": int(sub[ycol].sum()),
            "neg": int((sub[ycol] == 0).sum()),
            "pos_pct": round(float(sub[ycol].mean() * 100.0), 2),
        }
        for p, sub in parts.items()
    }
    ov = compute_overlap_matrix(parts, all_cols, ycol, cross_role_namespaces=cross_ns)
    return {"class_distribution": dist, "overlap_matrix": ov}


def main() -> None:
    bank_df = generate_banking_dataset(n_transactions=5000, seed=42)
    ins_df = generate_insurance_claims_dataset(n_claims=2600, seed=42)
    loan_df = generate_lending_dataset(n_apps=2600, seed=42)
    hard_bank_df = generate_hard_overlapping_banking(n_transactions=4000, seed=101)

    configs = [
        (
            "banking",
            bank_df,
            "is_fraud_label",
            "timestamp",
            "sender_account_token",
            ["sender_account_token", "receiver_account_token", "device_token", "ip_token"],
            [("account", "sender_account_token"), ("account", "receiver_account_token"), ("device", "device_token"), ("ip", "ip_token")],
        ),
        (
            "insurance",
            ins_df,
            "is_fraud_label",
            "submission_date",
            "claimant_token",
            ["claimant_token", "provider_token", "agent_token", "payment_account_token"],
            [("claimant", "claimant_token"), ("provider", "provider_token"), ("agent", "agent_token"), ("payment", "payment_account_token")],
        ),
        (
            "lending",
            loan_df,
            "is_anomaly_label",
            "application_timestamp",
            "applicant_token",
            ["applicant_token", "device_token", "bank_account_token", "introducer_token"],
            [("applicant", "applicant_token"), ("device", "device_token"), ("bank", "bank_account_token"), ("introducer", "introducer_token")],
        ),
        (
            "hard_overlapping_banking",
            hard_bank_df,
            "is_fraud_label",
            "timestamp",
            "sender_account_token",
            ["sender_account_token", "receiver_account_token", "device_token", "ip_token"],
            [("account", "sender_account_token"), ("account", "receiver_account_token"), ("device", "device_token"), ("ip", "ip_token")],
        ),
    ]

    overlap_matrix_out: dict[str, Any] = {}
    sample_dist_out: dict[str, Any] = {}

    for name, df, ycol, ts_col, gcol, cols, ns in configs:
        before = _measure_before_sender_only(df, ycol, gcol, cols, ns)
        after = split_by_joint_entity_components(
            df, entity_namespaces=ns, label_col=ycol, ts_col=ts_col, train_frac=0.60, val_frac=0.20, test_frac=0.20, seed=42
        )

        overlap_matrix_out[name] = {
            "before_sender_only_gss": before["overlap_matrix"],
            "after_joint_component_isolation": after["overlap_matrix"],
            "component_split_violations": after["component_split_violations"],
            "isolation_status": "ZERO_OVERLAP_ACHIEVED" if after["overlap_matrix"]["max_cross_partition_overlap"] == 0 else "OVERLAP_PRESENT",
            "partition_viability_status": after["status"],
            "block_reasons": after["block_reasons"],
        }
        sample_dist_out[name] = {
            "total_records": len(df),
            "before_sender_only_gss": before["class_distribution"],
            "after_joint_component_isolation": {
                "status": after["status"],
                "viable": after["viable"],
                "block_reasons": after["block_reasons"],
                "num_components": after["num_components"],
                "largest_component_size": after["largest_component_size"],
                "top_10_component_sizes": after["top_10_component_sizes"],
                "entity_counts": after["entity_counts"],
                "excluded_records": after["excluded_records"],
                "partitions": after["class_distribution"],
            },
        }

    # Include chronological audit verification
    chrono = run_leakage_audit(output_dir="reports/leakage_audit")
    overlap_matrix_out["chronological_60_20_20_fraud_overlap"] = chrono

    Path("reports/ENTITY_SPLIT_OVERLAP_MATRIX.json").write_text(json.dumps(overlap_matrix_out, indent=2), encoding="utf-8")
    Path("reports/ENTITY_SPLIT_SAMPLE_DISTRIBUTION.json").write_text(json.dumps(sample_dist_out, indent=2), encoding="utf-8")
    print(json.dumps({
        k: {
            "before_max_overlap": v["before_sender_only_gss"]["max_cross_partition_overlap"],
            "after_max_overlap": v["after_joint_component_isolation"]["max_cross_partition_overlap"],
            "viable": v["partition_viability_status"],
            "block_reasons": v["block_reasons"],
        }
        for k, v in overlap_matrix_out.items()
        if isinstance(v, dict) and "after_joint_component_isolation" in v
    }, indent=2))


if __name__ == "__main__":
    main()
