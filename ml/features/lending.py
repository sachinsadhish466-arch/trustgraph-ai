"""Causal, zero-leakage feature engineering for Lending & NBFC Risk Intelligence.

Governance: No protected personal characteristics are ever included in this feature set.
"""

from collections import defaultdict
from datetime import datetime
import math
from typing import Any

import pandas as pd

LENDING_FEATURE_COLUMNS = [
    "log_requested_amount",
    "income_band_ordinal",
    "amount_to_income_limit_ratio",
    "applicant_prior_apps_48h",
    "applicant_total_prior_apps",
    "doc_hash_reuse_count",
    "shared_device_applicants",
    "shared_bank_applicants",
    "introducer_volume",
    "has_introducer",
    "num_documents",
]

INCOME_BAND_ORDINAL = {
    "BAND_LOW": 1.0,
    "BAND_LOWER_MID": 2.0,
    "BAND_MID": 3.0,
    "BAND_UPPER_MID": 4.0,
    "BAND_HIGH": 5.0,
}

INCOME_BAND_LIMIT = {
    "BAND_LOW": 80000.0,
    "BAND_LOWER_MID": 180000.0,
    "BAND_MID": 350000.0,
    "BAND_UPPER_MID": 750000.0,
    "BAND_HIGH": 1500000.0,
}


def compute_lending_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Compute causal features for loan applications without protected personal attributes."""
    ordered = df.sort_values("application_timestamp").reset_index(drop=True)

    app_times: dict[str, list[float]] = defaultdict(list)
    doc_counts: dict[str, int] = defaultdict(int)
    dev_apps: dict[str, set[str]] = defaultdict(set)
    bank_apps: dict[str, set[str]] = defaultdict(set)
    intro_counts: dict[str, int] = defaultdict(int)

    rows: list[dict[str, float]] = []
    for row in ordered.itertuples(index=False):
        ts = row.application_timestamp
        if isinstance(ts, str):
            ts = datetime.fromisoformat(ts)
        ts_sec = ts.timestamp()
        amt = float(row.requested_amount)
        band = str(row.income_band)
        applicant = row.applicant_token
        dev = row.device_token
        bank = row.bank_account_token
        intro = getattr(row, "introducer_token", None)
        raw_docs = getattr(row, "document_hashes", None)
        docs = [] if raw_docs is None else list(raw_docs)

        prior_list = app_times[applicant]
        prior_48h = sum(1 for t in prior_list if (ts_sec - t) <= 48 * 3600.0)
        max_doc_reuse = max([doc_counts[d] for d in docs], default=0)

        rows.append(
            {
                "log_requested_amount": math.log1p(amt),
                "income_band_ordinal": INCOME_BAND_ORDINAL.get(band, 3.0),
                "amount_to_income_limit_ratio": min(amt / INCOME_BAND_LIMIT.get(band, 350000.0), 15.0),
                "applicant_prior_apps_48h": float(prior_48h),
                "applicant_total_prior_apps": float(len(prior_list)),
                "doc_hash_reuse_count": float(max_doc_reuse),
                "shared_device_applicants": float(len(dev_apps[dev] | {applicant})),
                "shared_bank_applicants": float(len(bank_apps[bank] | {applicant})),
                "introducer_volume": float(intro_counts[intro]) if intro else 0.0,
                "has_introducer": 1.0 if intro else 0.0,
                "num_documents": float(len(docs)),
            }
        )

        prior_list.append(ts_sec)
        for d in docs:
            doc_counts[d] += 1
        dev_apps[dev].add(applicant)
        bank_apps[bank].add(applicant)
        if intro:
            intro_counts[intro] += 1

    return pd.DataFrame(rows, columns=LENDING_FEATURE_COLUMNS)


def compute_single_lending_features(
    *,
    requested_amount: float,
    income_band: str,
    doc_hashes: list[str],
    has_introducer: bool,
    applicant_prior_apps_48h: int,
    applicant_total_prior_apps: int,
    doc_hash_reuse_count: int,
    graph_signals: dict[str, Any],
) -> dict[str, float]:
    return {
        "log_requested_amount": math.log1p(requested_amount),
        "income_band_ordinal": INCOME_BAND_ORDINAL.get(income_band, 3.0),
        "amount_to_income_limit_ratio": min(requested_amount / INCOME_BAND_LIMIT.get(income_band, 350000.0), 15.0),
        "applicant_prior_apps_48h": float(applicant_prior_apps_48h),
        "applicant_total_prior_apps": float(applicant_total_prior_apps),
        "doc_hash_reuse_count": float(doc_hash_reuse_count),
        "shared_device_applicants": float(max(1, graph_signals.get("shared_device_applicants", 1))),
        "shared_bank_applicants": float(max(1, graph_signals.get("shared_bank_applicants", 1))),
        "introducer_volume": float(graph_signals.get("introducer_volume", 0)),
        "has_introducer": 1.0 if has_introducer else 0.0,
        "num_documents": float(len(doc_hashes)),
    }
