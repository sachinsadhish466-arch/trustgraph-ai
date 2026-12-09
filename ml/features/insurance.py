"""Causal, zero-leakage feature engineering for Insurance Claims Intelligence."""

from collections import defaultdict
from datetime import datetime
import math
from typing import Any

import pandas as pd

INSURANCE_FEATURE_COLUMNS = [
    "log_claim_amount",
    "amount_vs_type_baseline",
    "days_policy_to_incident",
    "days_incident_to_submission",
    "is_early_claim",
    "doc_hash_reuse_count",
    "claimant_prior_claims",
    "policy_prior_claims",
    "shared_payment_claimants",
    "provider_claim_volume",
    "agent_claim_volume",
    "agent_provider_pair_count",
    "num_supporting_docs",
]

TYPE_BASELINES = {
    "HEALTH_HOSPITALIZATION": 85000.0,
    "MOTOR_ACCIDENT": 42000.0,
    "MOTOR_THEFT": 195000.0,
    "LIFE_TERM": 450000.0,
    "PROPERTY_FIRE": 260000.0,
}


def _to_dt(val: Any) -> datetime:
    return datetime.fromisoformat(val) if isinstance(val, str) else val


def compute_insurance_features_batch(df: pd.DataFrame) -> pd.DataFrame:
    """Compute strictly causal features over chronologically ordered insurance claims."""
    ordered = df.sort_values("submission_date").reset_index(drop=True)

    doc_hash_counts: dict[str, int] = defaultdict(int)
    claimant_counts: dict[str, int] = defaultdict(int)
    policy_counts: dict[str, int] = defaultdict(int)
    payment_claimants: dict[str, set[str]] = defaultdict(set)
    provider_counts: dict[str, int] = defaultdict(int)
    agent_counts: dict[str, int] = defaultdict(int)
    pair_counts: dict[tuple[str, str], int] = defaultdict(int)

    rows: list[dict[str, float]] = []
    for row in ordered.itertuples(index=False):
        pol_start = _to_dt(row.policy_start_date)
        inc_dt = _to_dt(row.incident_date)
        sub_dt = _to_dt(row.submission_date)
        amt = float(row.claim_amount)
        ctype = str(row.claim_type)
        base_amt = TYPE_BASELINES.get(ctype, 85000.0)

        days_pol_inc = max((inc_dt - pol_start).total_seconds() / 86400.0, 0.0)
        days_inc_sub = max((sub_dt - inc_dt).total_seconds() / 86400.0, 0.0)
        raw_docs = getattr(row, "supporting_document_hashes", None)
        docs = [] if raw_docs is None else list(raw_docs)
        max_doc_reuse = max([doc_hash_counts[d] for d in docs], default=0)

        pay_acct = row.payment_account_token
        prov = row.provider_token
        agt = row.agent_token
        claimant = row.claimant_token
        pol = row.policy_token

        shared_pay = len(payment_claimants[pay_acct] | {claimant})

        rows.append(
            {
                "log_claim_amount": math.log1p(amt),
                "amount_vs_type_baseline": min(amt / base_amt, 20.0),
                "days_policy_to_incident": min(days_pol_inc, 1200.0),
                "days_incident_to_submission": min(days_inc_sub, 180.0),
                "is_early_claim": 1.0 if days_pol_inc <= 20.0 else 0.0,
                "doc_hash_reuse_count": float(max_doc_reuse),
                "claimant_prior_claims": float(claimant_counts[claimant]),
                "policy_prior_claims": float(policy_counts[pol]),
                "shared_payment_claimants": float(shared_pay),
                "provider_claim_volume": float(provider_counts[prov]),
                "agent_claim_volume": float(agent_counts[agt]),
                "agent_provider_pair_count": float(pair_counts[(agt, prov)]),
                "num_supporting_docs": float(len(docs)),
            }
        )

        for d in docs:
            doc_hash_counts[d] += 1
        claimant_counts[claimant] += 1
        policy_counts[pol] += 1
        payment_claimants[pay_acct].add(claimant)
        provider_counts[prov] += 1
        agent_counts[agt] += 1
        pair_counts[(agt, prov)] += 1

    return pd.DataFrame(rows, columns=INSURANCE_FEATURE_COLUMNS)


def compute_single_insurance_features(
    *,
    claim_amount: float,
    claim_type: str,
    policy_start_date: datetime,
    incident_date: datetime,
    submission_date: datetime,
    doc_hashes: list[str],
    doc_hash_reuse_count: int,
    claimant_prior_claims: int,
    policy_prior_claims: int,
    agent_claim_volume: int,
    graph_signals: dict[str, Any],
) -> dict[str, float]:
    base_amt = TYPE_BASELINES.get(claim_type, 85000.0)
    days_pol_inc = max((incident_date - policy_start_date).total_seconds() / 86400.0, 0.0)
    days_inc_sub = max((submission_date - incident_date).total_seconds() / 86400.0, 0.0)

    return {
        "log_claim_amount": math.log1p(claim_amount),
        "amount_vs_type_baseline": min(claim_amount / base_amt, 20.0),
        "days_policy_to_incident": min(days_pol_inc, 1200.0),
        "days_incident_to_submission": min(days_inc_sub, 180.0),
        "is_early_claim": 1.0 if days_pol_inc <= 20.0 else 0.0,
        "doc_hash_reuse_count": float(doc_hash_reuse_count),
        "claimant_prior_claims": float(claimant_prior_claims),
        "policy_prior_claims": float(policy_prior_claims),
        "shared_payment_claimants": float(max(1, graph_signals.get("shared_payment_claimants", 1))),
        "provider_claim_volume": float(graph_signals.get("provider_claim_volume", 0)),
        "agent_claim_volume": float(agent_claim_volume),
        "agent_provider_pair_count": float(graph_signals.get("agent_provider_pair_count", 0)),
        "num_supporting_docs": float(len(doc_hashes)),
    }
