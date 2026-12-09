"""Automated Data Leakage & Entity-Overlap Audit script."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import pandas as pd

from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)

FORBIDDEN_LEAKAGE_COLS = {
    "is_fraud_label",
    "is_duplicate_label",
    "is_anomaly_label",
    "fraud_pattern",
    "anomaly_pattern",
    "fraudulent",
    "fraud_risk_score",
    "approved_amount",
    "payout_amount",
    "claim_status",
}


def audit_entity_overlap(df: pd.DataFrame, entity_cols: list[str], train_frac: float = 0.6, val_frac: float = 0.2) -> dict[str, Any]:
    n = len(df)
    tr_end = int(n * train_frac)
    va_end = int(n * (train_frac + val_frac))
    train_df = df.iloc[:tr_end]
    test_df = df.iloc[va_end:]

    overlap_stats = {}
    for col in entity_cols:
        if col not in df.columns:
            continue
        tr_set = set(train_df[col].dropna().astype(str))
        te_set = set(test_df[col].dropna().astype(str))
        overlap = tr_set.intersection(te_set)
        overlap_stats[col] = {
            "train_unique": len(tr_set),
            "test_unique": len(te_set),
            "overlap_count": len(overlap),
            "test_overlap_ratio": round(len(overlap) / max(len(te_set), 1), 4),
        }
    return overlap_stats


def audit_fraud_entity_overlap(df: pd.DataFrame, label_col: str, entity_cols: list[str], train_frac: float = 0.6, val_frac: float = 0.2) -> dict[str, Any]:
    """Specifically check if FRAUD entities in test appeared in FRAUD rows of training."""
    n = len(df)
    tr_end = int(n * train_frac)
    va_end = int(n * (train_frac + val_frac))
    tr_pos = df.iloc[:tr_end]
    tr_pos = tr_pos[tr_pos[label_col] == 1]
    te_pos = df.iloc[va_end:]
    te_pos = te_pos[te_pos[label_col] == 1]

    out = {}
    for col in entity_cols:
        if col not in df.columns:
            continue
        s1 = set(tr_pos[col].dropna().astype(str))
        s2 = set(te_pos[col].dropna().astype(str))
        ov = s1.intersection(s2)
        out[col] = {
            "train_fraud_unique": len(s1),
            "test_fraud_unique": len(s2),
            "fraud_entity_overlap": len(ov),
        }
    return out


def run_leakage_audit(output_dir: str = "reports/leakage_audit") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    bank_df = generate_banking_dataset(n_transactions=5000, seed=42)
    ins_df = generate_insurance_claims_dataset(n_claims=2600, seed=42)
    loan_df = generate_lending_dataset(n_apps=2600, seed=42)

    results = {
        "audited_at": datetime.now(timezone.utc).isoformat(),
        "banking_fraud_overlap": audit_fraud_entity_overlap(
            bank_df, "is_fraud_label", ["sender_account_token", "receiver_account_token", "device_token", "ip_token"]
        ),
        "insurance_fraud_overlap": audit_fraud_entity_overlap(
            ins_df, "is_fraud_label", ["claimant_token", "provider_token", "agent_token", "payment_account_token"]
        ),
        "lending_anomaly_overlap": audit_fraud_entity_overlap(
            loan_df, "is_anomaly_label", ["applicant_token", "device_token", "bank_account_token", "introducer_token"]
        ),
    }

    (out / "leakage_audit_summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    print(json.dumps(run_leakage_audit(), indent=2))
