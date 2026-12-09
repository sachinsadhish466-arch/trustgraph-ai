"""Pandera-based data quality & governance validation pipeline across synthetic and external datasets."""

from datetime import datetime, timezone
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pandera.pandas as pa
from pandera.pandas import Check, Column, DataFrameSchema

from database.seed.generators import (
    generate_banking_dataset,
    generate_insurance_claims_dataset,
    generate_lending_dataset,
)

BANKING_SCHEMA = DataFrameSchema(
    {
        "transaction_id": Column(str, checks=Check.str_length(min_value=4), unique=True, nullable=False),
        "sender_account_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "receiver_account_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "amount": Column(float, checks=Check.gt(0.0), nullable=False),
        "currency": Column(str, checks=Check.isin(["INR", "USD", "EUR"]), nullable=False),
        "beneficiary_age": Column(int, checks=Check.ge(0), nullable=False),
        "is_fraud_label": Column(int, checks=Check.isin([0, 1]), nullable=False),
    },
    strict=False,
)

INSURANCE_SCHEMA = DataFrameSchema(
    {
        "claim_id": Column(str, checks=Check.str_length(min_value=4), unique=True, nullable=False),
        "policy_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "claimant_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "provider_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "agent_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "claim_amount": Column(float, checks=Check.gt(0.0), nullable=False),
        "payment_account_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "is_fraud_label": Column(int, checks=Check.isin([0, 1]), nullable=False),
        "is_duplicate_label": Column(int, checks=Check.isin([0, 1]), nullable=False),
    },
    strict=False,
)

LENDING_SCHEMA = DataFrameSchema(
    {
        "application_id": Column(str, checks=Check.str_length(min_value=4), unique=True, nullable=False),
        "applicant_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "requested_amount": Column(float, checks=Check.gt(0.0), nullable=False),
        "income_band": Column(
            str,
            checks=Check.isin(["BAND_LOW", "BAND_LOWER_MID", "BAND_MID", "BAND_UPPER_MID", "BAND_HIGH"]),
            nullable=False,
        ),
        "device_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "bank_account_token": Column(str, checks=Check.str_length(min_value=4), nullable=False),
        "is_anomaly_label": Column(int, checks=Check.isin([0, 1]), nullable=False),
    },
    strict=False,
)


def evaluate_dataframe_quality(
    name: str,
    df: pd.DataFrame,
    *,
    schema: DataFrameSchema | None = None,
    id_col: str | None = None,
    amount_col: str | None = None,
    label_col: str | None = None,
) -> dict[str, Any]:
    missing_counts = {str(c): int(v) for c, v in df.isna().sum().items() if int(v) > 0}
    hashable_cols = [
        c
        for c in df.columns
        if df[c].apply(lambda x: not isinstance(x, (list, dict, np.ndarray))).all()
    ]
    dup_rows = int(df.duplicated(subset=hashable_cols).sum()) if (len(df) and hashable_cols) else 0
    dup_ids = int(df[id_col].duplicated().sum()) if id_col and id_col in df.columns else 0

    invalid_amounts = int((pd.to_numeric(df[amount_col], errors="coerce") <= 0).sum()) if amount_col and amount_col in df.columns else 0
    outlier_count = 0
    if amount_col and amount_col in df.columns and len(df) > 10:
        vals = pd.to_numeric(df[amount_col], errors="coerce").dropna()
        q99 = float(np.percentile(vals, 99))
        outlier_count = int((vals > q99).sum())

    label_balance = {}
    if label_col and label_col in df.columns:
        vc = df[label_col].value_counts(normalize=True).to_dict()
        label_balance = {str(k): round(float(v), 4) for k, v in vc.items()}

    pandera_passed = True
    pandera_errors: list[str] = []
    if schema is not None:
        try:
            schema.validate(df, lazy=True)
        except pa.errors.SchemaErrors as exc:
            pandera_passed = False
            pandera_errors = [str(e) for e in exc.failure_cases.head(10).to_dict(orient="records")]

    return {
        "dataset": name,
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "row_count": int(len(df)),
        "column_count": int(len(df.columns)),
        "missing_value_columns": missing_counts,
        "duplicate_rows": dup_rows,
        "duplicate_ids": dup_ids,
        "invalid_amounts": invalid_amounts,
        "p99_amount_outliers": outlier_count,
        "class_balance": label_balance,
        "pandera_passed": pandera_passed,
        "pandera_errors": pandera_errors,
    }


def run_all_validations(output_dir: str = "reports/data_quality") -> dict[str, Any]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    reports: dict[str, Any] = {}
    reports["synthetic_banking"] = evaluate_dataframe_quality(
        "synthetic_banking",
        generate_banking_dataset(n_transactions=2000, seed=42),
        schema=BANKING_SCHEMA,
        id_col="transaction_id",
        amount_col="amount",
        label_col="is_fraud_label",
    )
    reports["synthetic_insurance"] = evaluate_dataframe_quality(
        "synthetic_insurance",
        generate_insurance_claims_dataset(n_claims=1200, seed=42),
        schema=INSURANCE_SCHEMA,
        id_col="claim_id",
        amount_col="claim_amount",
        label_col="is_fraud_label",
    )
    reports["synthetic_lending"] = evaluate_dataframe_quality(
        "synthetic_lending",
        generate_lending_dataset(n_apps=1200, seed=42),
        schema=LENDING_SCHEMA,
        id_col="application_id",
        amount_col="requested_amount",
        label_col="is_anomaly_label",
    )

    # Also validate any downloaded external datasets in data/raw/ and data/samples/
    for ext_name, pattern in [
        ("gnotheia_v1", "data/raw/insurance/gnotheia/v1/*.parquet"),
        ("gnotheia_v2", "data/raw/insurance/gnotheia/v2/*.parquet"),
        ("free_insurance_sample", "data/samples/free_insurance_100m/*.parquet"),
        ("amlsim_20k_fanin_cycle_tx", "data/raw/banking/amlsim/20K_fanin200cycle200/transactions.csv"),
        ("amlsim_20k_fanin_cycle_nodes", "data/raw/banking/amlsim/20K_fanin200cycle200/nodes.csv"),
        ("insurance_generated_100k", "data/raw/insurance/generated/*.parquet"),
    ]:
        matches = sorted(Path(".").glob(pattern))
        if matches:
            p = matches[0]
            df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, nrows=50000)
            reports[ext_name] = evaluate_dataframe_quality(ext_name, df)

    (out / "data_quality_summary.json").write_text(json.dumps(reports, indent=2), encoding="utf-8")

    md_lines = ["# Automated Data Quality Report", ""]
    for name, r in reports.items():
        md_lines.extend(
            [
                f"## `{name}`",
                f"- Rows: {r['row_count']} | Columns: {r['column_count']}",
                f"- Pandera Validation: **{'PASSED' if r['pandera_passed'] else 'FAILED'}**",
                f"- Missing Columns: `{r['missing_value_columns']}`",
                f"- Duplicate IDs: {r['duplicate_ids']} | Invalid Amounts: {r['invalid_amounts']} | P99 Outliers: {r['p99_amount_outliers']}",
                f"- Class Balance: `{r['class_balance']}`",
                "",
            ]
        )
    (out / "DATA_QUALITY_REPORT.md").write_text("\n".join(md_lines), encoding="utf-8")
    return reports


if __name__ == "__main__":
    res = run_all_validations()
    print(json.dumps({k: {"rows": v["row_count"], "pandera_passed": v["pandera_passed"]} for k, v in res.items()}, indent=2))
