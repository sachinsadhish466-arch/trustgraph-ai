"""Configurable dataset download manager supporting GitHub, Hugging Face, and Kaggle CLI.

Never stores credentials in code, never logs secrets, never bypasses Kaggle competition gates,
and never downloads oversized datasets without explicit user confirmation.
"""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
from typing import Any

from backend.core.logging import get_logger

logger = get_logger(__name__)

DATASET_CATALOG: dict[str, dict[str, Any]] = {
    "amlsim_source": {
        "name": "IBM AMLSim Simulator",
        "domain": "banking",
        "source_type": "github",
        "source_url": "https://github.com/IBM/AMLSim.git",
        "target_dir": "data/raw/banking/amlsim_source",
        "publisher": "IBM",
        "licence": "Apache-2.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Synthetic multi-agent AML network simulator; requires Java/Maven for full Java runner or Python scripts for graph generation.",
        "intended_usage": "Synthetic banking transaction and money-laundering network research.",
        "label_definition": "is_fraud / is_sar on generated transactions and alert accounts",
    },
    "amlsim_scenarios": {
        "name": "IBM AMLSim Pre-Generated 20K Network Scenarios",
        "domain": "banking",
        "source_type": "local_extracted",
        "source_url": "https://github.com/IBM/AMLSim/tree/master/sample",
        "target_dir": "data/raw/banking/amlsim",
        "publisher": "IBM",
        "licence": "Apache-2.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Synthetic AML multi-agent scenarios (20K_cycle200, 20K_fanin200, 20K_fanin200cycle200); node-level isFraud labels.",
        "intended_usage": "Money-mule node & transaction network classification and unseen-graph validation.",
        "label_definition": "isFraud (0/1 on nodes.csv) & fraudStep",
    },
    "ibm_aml": {
        "name": "IBM Transactions for Anti-Money Laundering (AML-Data)",
        "domain": "banking",
        "source_type": "kaggle_dataset",
        "kaggle_ref": "ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
        "source_url": "https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml",
        "target_dir": "data/raw/banking/ibm_aml",
        "publisher": "IBM / Erik Altman",
        "licence": "CDLA-Sharing-1.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": False,
        "large_dataset": True,
        "limitations": "Synthetic AML dataset; CDLA-Sharing-1.0 prohibits raw dataset redistribution.",
        "intended_usage": "Bank transfer, payment, and money-laundering pattern modeling.",
        "label_definition": "Is Laundering (binary 0/1)",
    },
    "paysim": {
        "name": "PaySim Mobile Money Simulator",
        "domain": "banking",
        "source_type": "kaggle_dataset",
        "kaggle_ref": "ealaxi/paysim1",
        "source_url": "https://www.kaggle.com/datasets/ealaxi/paysim1",
        "target_dir": "data/raw/banking/paysim",
        "publisher": "Edgar Alonso Lopez-Rojas",
        "licence": "CC BY-SA 4.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Synthetic mobile money simulation; not real institutional banking data.",
        "intended_usage": "Mobile money fraud, velocity, and balance anomaly benchmarking.",
        "label_definition": "isFraud (binary 0/1)",
    },
    "ulb_creditcard": {
        "name": "ULB / Worldline Credit Card Fraud Detection",
        "domain": "banking",
        "source_type": "kaggle_dataset",
        "kaggle_ref": "mlg-ulb/creditcardfraud",
        "source_url": "https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud",
        "target_dir": "data/raw/banking/ulb_creditcard",
        "publisher": "ULB Machine Learning Group",
        "licence": "DbCL-1.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": False,
        "large_dataset": False,
        "limitations": "Only 2 days of European card transactions; 28 PCA-transformed features (V1-V28) limit interpretability and temporal generalization.",
        "intended_usage": "Imbalanced fraud classification, PR-AUC, and calibration benchmarking.",
        "label_definition": "Class (1=fraud, 0=legitimate)",
    },
    "ieee_cis": {
        "name": "IEEE-CIS Fraud Detection",
        "domain": "banking",
        "source_type": "kaggle_competition",
        "kaggle_ref": "ieee-fraud-detection",
        "source_url": "https://www.kaggle.com/competitions/ieee-fraud-detection/data",
        "target_dir": "data/raw/banking/ieee_cis",
        "publisher": "IEEE-CIS / Vesta",
        "licence": "Kaggle Competition Rules (Non-Commercial Research/Education)",
        "commercial_usage_allowed": False,
        "redistribution_allowed": False,
        "large_dataset": True,
        "limitations": "Restricted to permitted non-commercial academic/educational competition terms; requires manual rule acceptance.",
        "intended_usage": "Non-commercial fraud classification research.",
        "label_definition": "isFraud (binary 0/1)",
    },
    "gnotheia_v1": {
        "name": "GNOTHEIA Synthetic Insurance Dataset",
        "domain": "insurance",
        "source_type": "huggingface",
        "hf_repo": "gratex/GNOTHEIA-synthetic-insurance-dataset",
        "source_url": "https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset",
        "target_dir": "data/raw/insurance/gnotheia/v1",
        "publisher": "Gratex",
        "licence": "Apache-2.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Small synthetic property insurance dataset (863 rows); suitable for RAG/policy context and document intelligence, not large fraud classification.",
        "intended_usage": "Insurance policy & claim context retrieval and document intelligence.",
        "label_definition": "Policy/claim context attributes (not large-scale fraud classification)",
    },
    "gnotheia_v2": {
        "name": "GNOTHEIA Synthetic Insurance Dataset v2",
        "domain": "insurance",
        "source_type": "huggingface",
        "hf_repo": "gratex/GNOTHEIA-synthetic-insurance-dataset-v2",
        "source_url": "https://huggingface.co/datasets/gratex/GNOTHEIA-synthetic-insurance-dataset-v2",
        "target_dir": "data/raw/insurance/gnotheia/v2",
        "publisher": "Gratex",
        "licence": "Apache-2.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Small synthetic property insurance dataset v2 (2,305 rows); suitable for RAG/document intelligence.",
        "intended_usage": "Insurance knowledge retrieval and document context testing.",
        "label_definition": "Policy/claim context attributes",
    },
    "insurance_generator": {
        "name": "Synthetic Insurance Claims Generator",
        "domain": "insurance",
        "source_type": "github",
        "source_url": "https://github.com/MobeenFatimaa/Insurance-Claim-Fraud-Detection-Dataset-Generator.git",
        "target_dir": "data/raw/insurance/synthetic_claims",
        "publisher": "MobeenFatimaa",
        "licence": "Apache-2.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Independent open-source synthetic generator; includes weighted risk-score flags that must be audited/ablated to avoid trivial linear leakage.",
        "intended_usage": "Independent synthetic insurance schema inspection and baseline validation.",
        "label_definition": "fraudulent (Yes/No derived from multi-indicator weighted risk score + N(0,4) noise)",
    },
    "insurance_generated": {
        "name": "Generated Insurance Claims Dataset (100K)",
        "domain": "insurance",
        "source_type": "local_generated",
        "source_url": "https://github.com/MobeenFatimaa/Insurance-Claim-Fraud-Detection-Dataset-Generator",
        "target_dir": "data/raw/insurance/generated",
        "publisher": "MobeenFatimaa (Apache-2.0 generator)",
        "licence": "Apache-2.0",
        "commercial_usage_allowed": True,
        "redistribution_allowed": True,
        "large_dataset": False,
        "limitations": "Synthetic generator with post-decision columns (claim_status=Denied, approved_amount, payout_amount, fraud_risk_score) that MUST be excluded during ML training.",
        "intended_usage": "Independent insurance fraud benchmarking after leakage column removal.",
        "label_definition": "fraudulent (Yes/No)",
    },
    "free_insurance_100m_sample": {
        "name": "FreeInsuranceClaims100M (Sample Preview Only)",
        "domain": "insurance",
        "source_type": "huggingface_sample",
        "hf_repo": "kalpanasubramani/FreeInsuranceClaims100M",
        "source_url": "https://huggingface.co/datasets/kalpanasubramani/FreeInsuranceClaims100M",
        "target_dir": "data/samples/free_insurance_100m",
        "publisher": "kalpanasubramani",
        "licence": "CC-BY-NC-4.0 (Non-Commercial Only)",
        "commercial_usage_allowed": False,
        "redistribution_allowed": False,
        "large_dataset": True,
        "limitations": "CC-BY-NC-4.0 prohibits commercial use; full dataset is 100M records so only a 2,000-row sample is fetched for schema/ETL testing.",
        "intended_usage": "Non-commercial schema inspection, Parquet ETL testing, and data-quality validation.",
        "label_definition": "is_fraud_flagged_ground_truth (boolean)",
    },
    "home_credit": {
        "name": "Home Credit Default Risk",
        "domain": "lending",
        "source_type": "kaggle_competition",
        "kaggle_ref": "home-credit-default-risk",
        "source_url": "https://www.kaggle.com/competitions/home-credit-default-risk/data",
        "target_dir": "data/raw/lending/home_credit",
        "publisher": "Home Credit",
        "licence": "Kaggle Competition Rules (Non-Commercial Research/Education)",
        "commercial_usage_allowed": False,
        "redistribution_allowed": False,
        "large_dataset": True,
        "limitations": "Credit repayment/default task (NOT loan application fraud); requires manual competition rule acceptance.",
        "intended_usage": "Credit default prediction and multi-table SQL/PySpark feature engineering.",
        "label_definition": "TARGET (1=repayment difficulties, 0=repaid)",
    },
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _has_kaggle_auth() -> bool:
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    return kaggle_json.exists() or bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))


def download_dataset(
    dataset_id: str,
    *,
    confirm_large: bool = False,
    accept_competition_rules: bool = False,
    sample_rows: int = 2000,
) -> dict[str, Any]:
    if dataset_id not in DATASET_CATALOG:
        raise ValueError(f"Unknown dataset_id: {dataset_id}")

    meta = DATASET_CATALOG[dataset_id]
    target = Path(meta["target_dir"])
    target.mkdir(parents=True, exist_ok=True)
    stype = meta["source_type"]
    status_record: dict[str, Any] = {
        "dataset_id": dataset_id,
        "source_type": stype,
        "target_dir": str(target),
        "timestamp": datetime.now(timezone.utc).isoformat(),
        "status": "SKIPPED",
        "message": "",
    }

    if stype == "github":
        if (target / ".git").exists():
            proc = subprocess.run(["git", "-C", str(target), "pull", "--ff-only"], capture_output=True, text=True)
        else:
            proc = subprocess.run(["git", "clone", "--depth", "1", meta["source_url"], str(target)], capture_output=True, text=True)
        if proc.returncode == 0:
            status_record["status"] = "DOWNLOADED"
            status_record["message"] = "Cloned/updated public GitHub repository."
        else:
            status_record["status"] = "FAILED"
            status_record["message"] = proc.stderr.strip()[:400]
        return status_record

    if stype == "huggingface":
        try:
            from datasets import load_dataset

            ds = load_dataset(meta["hf_repo"])
            saved_files = []
            for split_name, split_ds in ds.items():
                out_pq = target / f"{split_name}.parquet"
                split_ds.to_parquet(str(out_pq))
                saved_files.append(out_pq.name)
            status_record["status"] = "DOWNLOADED"
            status_record["message"] = f"Saved splits to Parquet: {saved_files}"
        except Exception as exc:
            status_record["status"] = "FAILED"
            status_record["message"] = str(exc)[:400]
        return status_record

    if stype == "huggingface_sample":
        try:
            from datasets import load_dataset
            import pandas as pd

            if meta["large_dataset"] and not confirm_large:
                stream = load_dataset(meta["hf_repo"], split="train", streaming=True)
                rows = []
                for idx, row in enumerate(stream):
                    rows.append(row)
                    if idx + 1 >= sample_rows:
                        break
                df = pd.DataFrame(rows)
                out_pq = target / f"sample_{len(df)}.parquet"
                df.to_parquet(out_pq, index=False)
                status_record["status"] = "SAMPLED"
                status_record["message"] = f"Streamed {len(df)} sample rows (pass --confirm-large for full dataset)."
            else:
                ds = load_dataset(meta["hf_repo"])
                for split_name, split_ds in ds.items():
                    split_ds.to_parquet(str(target / f"{split_name}.parquet"))
                status_record["status"] = "DOWNLOADED"
                status_record["message"] = "Downloaded full Hugging Face dataset."
        except Exception as exc:
            status_record["status"] = "FAILED"
            status_record["message"] = str(exc)[:400]
        return status_record

    if stype in ("kaggle_dataset", "kaggle_competition"):
        if not _has_kaggle_auth():
            status_record["status"] = "AUTH_REQUIRED"
            status_record["message"] = (
                "Kaggle credentials not configured (~/.kaggle/kaggle.json or KAGGLE_USERNAME/KAGGLE_KEY). "
                "Configure credentials locally without committing secrets."
            )
            return status_record

        if stype == "kaggle_competition" and not accept_competition_rules:
            status_record["status"] = "RULES_CONFIRMATION_REQUIRED"
            status_record["message"] = (
                f"Competition '{meta['kaggle_ref']}' requires accepting Kaggle competition rules first "
                "and passing --accept-competition-rules."
            )
            return status_record

        if meta["large_dataset"] and not confirm_large:
            status_record["status"] = "CONFIRMATION_REQUIRED"
            status_record["message"] = f"Large dataset '{dataset_id}' skipped without --confirm-large."
            return status_record

        cmd = (
            ["kaggle", "datasets", "download", "-d", meta["kaggle_ref"], "-p", str(target), "--unzip"]
            if stype == "kaggle_dataset"
            else ["kaggle", "competitions", "download", "-c", meta["kaggle_ref"], "-p", str(target)]
        )
        proc = subprocess.run(cmd, capture_output=True, text=True)
        if proc.returncode == 0:
            status_record["status"] = "DOWNLOADED"
            status_record["message"] = "Kaggle download completed."
        else:
            status_record["status"] = "FAILED"
            status_record["message"] = proc.stderr.strip()[:400]
        return status_record

    return status_record


def main() -> None:
    parser = argparse.ArgumentParser(description="TRUSTGRAPH AI Dataset Download Manager")
    parser.add_argument("--datasets", nargs="*", default=["amlsim_source", "gnotheia_v1", "gnotheia_v2", "insurance_generator", "free_insurance_100m_sample"])
    parser.add_argument("--all", action="store_true", help="Attempt all configured datasets in catalog")
    parser.add_argument("--confirm-large", action="store_true", help="Allow downloading large datasets")
    parser.add_argument("--accept-competition-rules", action="store_true", help="Confirm competition rules accepted")
    parser.add_argument("--sample-rows", type=int, default=2000)
    args = parser.parse_args()

    selected = list(DATASET_CATALOG.keys()) if args.all else args.datasets
    results = []
    for ds_id in selected:
        res = download_dataset(
            ds_id,
            confirm_large=args.confirm_large,
            accept_competition_rules=args.accept_competition_rules,
            sample_rows=args.sample_rows,
        )
        results.append(res)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
