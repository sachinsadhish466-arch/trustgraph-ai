"""Configurable domain business rules engine and rules-only baseline scorer."""

from typing import Any
import numpy as np
import pandas as pd


BANKING_RULES = [
    {
        "rule_id": "BNK_R01",
        "name": "HIGH_VELOCITY_1H",
        "description": "Sender executed 3 or more transactions in the last 60 minutes",
        "weight": 0.22,
        "check": lambda f: f.get("tx_count_1h", 0) >= 3,
    },
    {
        "rule_id": "BNK_R02",
        "name": "MULE_FAN_IN_HUB",
        "description": "Beneficiary account received funds from 5+ unique senders",
        "weight": 0.25,
        "check": lambda f: f.get("receiver_unique_senders", 0) >= 5,
    },
    {
        "rule_id": "BNK_R03",
        "name": "RAPID_ONWARD_MOVEMENT",
        "description": "Account rapidly forwarding >=65% of recently received funds within 1 hour",
        "weight": 0.25,
        "check": lambda f: f.get("rapid_onward_ratio", 0) >= 0.65,
    },
    {
        "rule_id": "BNK_R04",
        "name": "DORMANT_REACTIVATION",
        "description": "Account inactive for >=15 days suddenly initiating high-value transfer",
        "weight": 0.24,
        "check": lambda f: f.get("is_dormant_reactivation", 0) >= 1.0,
    },
    {
        "rule_id": "BNK_R05",
        "name": "SHARED_DEVICE_CLUSTER",
        "description": "Device token shared across 3 or more distinct sender accounts",
        "weight": 0.22,
        "check": lambda f: f.get("shared_device_accounts", 1) >= 3,
    },
    {
        "rule_id": "BNK_R06",
        "name": "CIRCULAR_FLOW_DETECTED",
        "description": "Short 2-3 hop circular fund transfer path detected",
        "weight": 0.26,
        "check": lambda f: f.get("cycle_detected", 0) >= 1.0,
    },
    {
        "rule_id": "BNK_R07",
        "name": "HIGH_AMOUNT_NEW_BENEFICIARY",
        "description": "Transfer amount >=3.5x sender historical average to new beneficiary",
        "weight": 0.18,
        "check": lambda f: f.get("amount_vs_sender_avg", 1) >= 3.5 and f.get("is_new_beneficiary", 0) >= 1.0,
    },
]

INSURANCE_RULES = [
    {
        "rule_id": "INS_R01",
        "name": "DUPLICATE_DOCUMENT_HASH",
        "description": "Supporting document hash matches an earlier submitted claim",
        "weight": 0.35,
        "check": lambda f: f.get("doc_hash_reuse_count", 0) >= 1,
    },
    {
        "rule_id": "INS_R02",
        "name": "SUSPICIOUSLY_EARLY_CLAIM",
        "description": "Incident occurred within 20 days of policy inception",
        "weight": 0.25,
        "check": lambda f: f.get("is_early_claim", 0) >= 1.0,
    },
    {
        "rule_id": "INS_R03",
        "name": "SHARED_PAYMENT_ACCOUNT",
        "description": "Claim payout account shared across 2 or more distinct claimants",
        "weight": 0.28,
        "check": lambda f: f.get("shared_payment_claimants", 1) >= 2,
    },
    {
        "rule_id": "INS_R04",
        "name": "AGENT_PROVIDER_CLUSTER",
        "description": "Repeated high-frequency pairing between agent and hospital/garage provider",
        "weight": 0.22,
        "check": lambda f: f.get("agent_provider_pair_count", 0) >= 3,
    },
    {
        "rule_id": "INS_R05",
        "name": "CLAIM_AMOUNT_INFLATION",
        "description": "Claim amount exceeds 2.2x typical baseline for claim type",
        "weight": 0.20,
        "check": lambda f: f.get("amount_vs_type_baseline", 1) >= 2.2,
    },
]

LENDING_RULES = [
    {
        "rule_id": "LND_R01",
        "name": "RAPID_REPEATED_APPLICATION",
        "description": "Multiple loan applications submitted by applicant within 48 hours",
        "weight": 0.28,
        "check": lambda f: f.get("applicant_prior_apps_48h", 0) >= 1,
    },
    {
        "rule_id": "LND_R02",
        "name": "DOCUMENT_HASH_REUSE",
        "description": "KYC/income document hash already observed in another application",
        "weight": 0.32,
        "check": lambda f: f.get("doc_hash_reuse_count", 0) >= 1,
    },
    {
        "rule_id": "LND_R03",
        "name": "SHARED_DEVICE_APPLICANTS",
        "description": "Device shared across 3+ distinct loan applicants",
        "weight": 0.26,
        "check": lambda f: f.get("shared_device_applicants", 1) >= 3,
    },
    {
        "rule_id": "LND_R04",
        "name": "SHARED_BANK_ACCOUNT",
        "description": "Disbursement bank account linked to 2+ distinct applicants",
        "weight": 0.28,
        "check": lambda f: f.get("shared_bank_applicants", 1) >= 2,
    },
    {
        "rule_id": "LND_R05",
        "name": "ELEVATED_AMOUNT_TO_INCOME",
        "description": "Requested loan amount exceeds 1.5x declared income band guideline",
        "weight": 0.20,
        "check": lambda f: f.get("amount_to_income_limit_ratio", 0) >= 1.5,
    },
]

RULES_BY_DOMAIN = {
    "banking": BANKING_RULES,
    "insurance": INSURANCE_RULES,
    "lending": LENDING_RULES,
}


def evaluate_rules(features: dict[str, float], domain: str) -> tuple[list[dict[str, Any]], float]:
    """Evaluate all configured domain rules against a single feature dictionary."""
    ruleset = RULES_BY_DOMAIN.get(domain, [])
    matched: list[dict[str, Any]] = []
    score_sum = 0.0
    for rule in ruleset:
        if rule["check"](features):
            matched.append(
                {
                    "rule_id": rule["rule_id"],
                    "name": rule["name"],
                    "description": rule["description"],
                    "weight": rule["weight"],
                }
            )
            score_sum += float(rule["weight"])
    return matched, min(score_sum, 1.0)


def rules_only_predict_proba(features_df: pd.DataFrame, domain: str) -> np.ndarray:
    """Compute rule-based probability-like score [0, 1] for model comparison."""
    scores = []
    for row in features_df.to_dict(orient="records"):
        _, rule_score = evaluate_rules(row, domain)
        scores.append(rule_score)
    return np.asarray(scores, dtype=float)
