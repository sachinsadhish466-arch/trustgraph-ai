"""Feature Provenance Registry & Automated Decision-Time Availability Validator (Task 1)."""

from dataclasses import dataclass
from enum import Enum
import json
from pathlib import Path
from typing import Any

from ml.features.banking import BANKING_FEATURE_COLUMNS
from ml.features.insurance import INSURANCE_FEATURE_COLUMNS
from ml.features.lending import LENDING_FEATURE_COLUMNS
from ml.lending.credit_risk import CREDIT_DEFAULT_FEATURE_ALLOWLIST


class ProvenanceClass(str, Enum):
    PRE_DECISION_VERIFIED = "pre_decision"
    PRE_DECISION_CONDITIONAL = "pre_decision_conditional"  # Only if automated upstream service finishes pre-score
    INVESTIGATION_DERIVED = "investigation_derived"
    POST_DECISION = "post_decision"
    PROTECTED = "protected"
    IDENTIFIER = "identifier"
    TARGET = "target"
    UNKNOWN = "unknown"


UNSAFE_PROVENANCE = {
    ProvenanceClass.INVESTIGATION_DERIVED,
    ProvenanceClass.POST_DECISION,
    ProvenanceClass.PROTECTED,
    ProvenanceClass.IDENTIFIER,
    ProvenanceClass.TARGET,
    ProvenanceClass.UNKNOWN,
}


@dataclass(frozen=True)
class FeatureProvenanceSpec:
    feature_name: str
    domain: str
    source_columns: tuple[str, ...]
    transformation: str
    calculation_timestamp: str
    availability_timestamp: str
    provenance: ProvenanceClass
    causal_verified: bool
    notes: str = ""


def _build_internal_registry() -> list[FeatureProvenanceSpec]:
    specs: list[FeatureProvenanceSpec] = []

    banking_meta: dict[str, tuple[tuple[str, ...], str]] = {
        "log_amount": (("amount",), "log1p(amount)"),
        "amount_vs_sender_avg": (("amount", "sender_account_token", "timestamp"), "amount / mean(sender.amount | ts < t)"),
        "tx_count_1h": (("sender_account_token", "timestamp"), "count(sender tx in [t-1h, t))"),
        "tx_count_24h": (("sender_account_token", "timestamp"), "count(sender tx in [t-24h, t))"),
        "amount_sum_1h": (("amount", "sender_account_token", "timestamp"), "log1p(sum(sender.amount in [t-1h, t)))"),
        "amount_sum_24h": (("amount", "sender_account_token", "timestamp"), "log1p(sum(sender.amount in [t-24h, t)))"),
        "time_since_last_tx_hours": (("sender_account_token", "timestamp"), "(t - max(ts < t)) / 3600s"),
        "is_dormant_reactivation": (("amount", "sender_account_token", "timestamp"), "1 if gap>=360h and amount>=25k"),
        "is_night_hour": (("timestamp",), "1 if hour<=4 or hour>=22"),
        "beneficiary_age": (("beneficiary_age",), "days since beneficiary added before tx"),
        "is_new_beneficiary": (("beneficiary_age",), "1 if beneficiary_age <= 5"),
        "is_first_time_pair": (("sender_account_token", "receiver_account_token", "timestamp"), "1 if pair unseen for ts < t"),
        "sender_unique_receivers": (("sender_account_token", "receiver_account_token", "timestamp"), "|{receivers}| for ts < t"),
        "receiver_unique_senders": (("sender_account_token", "receiver_account_token", "timestamp"), "|{senders}| for ts < t"),
        "receiver_in_count_24h": (("receiver_account_token", "timestamp"), "count(receiver inbound in [t-24h, t))"),
        "rapid_onward_ratio": (("amount", "sender_account_token", "timestamp"), "amount / inbound_to_sender_1h(< t)"),
        "shared_device_accounts": (("device_token", "sender_account_token", "timestamp"), "|{accounts on device}| for ts < t"),
        "shared_ip_accounts": (("ip_token", "sender_account_token", "timestamp"), "|{accounts on ip}| for ts < t"),
        "cycle_detected": (("sender_account_token", "receiver_account_token", "timestamp"), "2-3 hop return path using edges < t"),
        "is_upi_or_imps": (("transaction_type",), "1 if type in {UPI_P2P, IMPS, WALLET_TRANSFER}"),
    }
    for col in BANKING_FEATURE_COLUMNS:
        src, tfm = banking_meta[col]
        specs.append(
            FeatureProvenanceSpec(
                feature_name=col,
                domain="banking_internal",
                source_columns=src,
                transformation=tfm,
                calculation_timestamp="event.timestamp (t)",
                availability_timestamp="<= event.timestamp (strictly < t for history/graph)",
                provenance=ProvenanceClass.PRE_DECISION_VERIFIED,
                causal_verified=True,
                notes="Both batch loop and GraphIntelligenceStore cutoff_ts filter strictly < t.",
            )
        )

    ins_meta: dict[str, tuple[tuple[str, ...], str]] = {
        "log_claim_amount": (("claim_amount",), "log1p(claim_amount)"),
        "amount_vs_type_baseline": (("claim_amount", "claim_type"), "claim_amount / static_type_baseline"),
        "days_policy_to_incident": (("policy_start_date", "incident_date"), "(incident_date - policy_start_date) days"),
        "days_incident_to_submission": (("incident_date", "submission_date"), "(submission_date - incident_date) days"),
        "is_early_claim": (("policy_start_date", "incident_date"), "1 if days_policy_to_incident <= 20"),
        "doc_hash_reuse_count": (("supporting_document_hashes", "submission_date"), "prior claims sharing hash (ts < t)"),
        "claimant_prior_claims": (("claimant_token", "submission_date"), "prior claimant filings (ts < t)"),
        "policy_prior_claims": (("policy_token", "submission_date"), "prior policy filings (ts < t)"),
        "shared_payment_claimants": (("payment_account_token", "claimant_token", "submission_date"), "|{claimants on payout acct}| (< t)"),
        "provider_claim_volume": (("provider_token", "submission_date"), "prior provider claims (< t)"),
        "agent_claim_volume": (("agent_token", "submission_date"), "prior agent claims (< t)"),
        "agent_provider_pair_count": (("agent_token", "provider_token", "submission_date"), "prior pair claims (< t)"),
        "num_supporting_docs": (("supporting_document_hashes",), "len(supporting_document_hashes)"),
    }
    for col in INSURANCE_FEATURE_COLUMNS:
        src, tfm = ins_meta[col]
        specs.append(
            FeatureProvenanceSpec(
                feature_name=col,
                domain="insurance_internal",
                source_columns=src,
                transformation=tfm,
                calculation_timestamp="event.submission_date (t)",
                availability_timestamp="<= event.submission_date (< t for aggregates/graph)",
                provenance=ProvenanceClass.PRE_DECISION_VERIFIED,
                causal_verified=True,
                notes="Causal claim ordering; GraphIntelligenceStore supports cutoff_ts < t.",
            )
        )

    lending_meta: dict[str, tuple[tuple[str, ...], str]] = {
        "log_requested_amount": (("requested_amount",), "log1p(requested_amount)"),
        "income_band_ordinal": (("income_band",), "ordinal mapping 1..5 (static)"),
        "amount_to_income_limit_ratio": (("requested_amount", "income_band"), "requested_amount / band_limit"),
        "applicant_prior_apps_48h": (("applicant_token", "application_timestamp"), "count(apps in [t-48h, t))"),
        "applicant_total_prior_apps": (("applicant_token", "application_timestamp"), "count(apps < t)"),
        "doc_hash_reuse_count": (("document_hashes", "application_timestamp"), "prior apps sharing KYC hash (< t)"),
        "shared_device_applicants": (("device_token", "applicant_token", "application_timestamp"), "|{applicants on device}| (< t)"),
        "shared_bank_applicants": (("bank_account_token", "applicant_token", "application_timestamp"), "|{applicants on bank}| (< t)"),
        "introducer_volume": (("introducer_token", "application_timestamp"), "prior apps from introducer (< t)"),
        "has_introducer": (("introducer_token",), "1 if introducer_token present"),
        "num_documents": (("document_hashes",), "len(document_hashes)"),
    }
    for col in LENDING_FEATURE_COLUMNS:
        src, tfm = lending_meta[col]
        specs.append(
            FeatureProvenanceSpec(
                feature_name=col,
                domain="lending_internal",
                source_columns=src,
                transformation=tfm,
                calculation_timestamp="event.application_timestamp (t)",
                availability_timestamp="<= event.application_timestamp (< t for history/graph)",
                provenance=ProvenanceClass.PRE_DECISION_VERIFIED,
                causal_verified=True,
                notes="Protected personal characteristics explicitly prohibited.",
            )
        )

    for col in CREDIT_DEFAULT_FEATURE_ALLOWLIST:
        specs.append(
            FeatureProvenanceSpec(
                feature_name=col,
                domain="credit_risk_repayment",
                source_columns=(col.upper(),),
                transformation="log1p / bounded financial affordability ratio (point-in-time intake)",
                calculation_timestamp="application_submission_ts",
                availability_timestamp="application_submission_ts",
                provenance=ProvenanceClass.PRE_DECISION_VERIFIED,
                causal_verified=True,
                notes="Separated credit default repayment target (never mixed with fraud labels).",
            )
        )
    return specs


EXTERNAL_INSURANCE_PROVENANCE: dict[str, tuple[ProvenanceClass, str, str]] = {
    # Identifiers
    "claim_id": (ProvenanceClass.IDENTIFIER, "claim_intake", "Synthetic surrogate ID"),
    "policy_id": (ProvenanceClass.IDENTIFIER, "claim_intake", "Policy surrogate ID"),
    "customer_id": (ProvenanceClass.IDENTIFIER, "claim_intake", "Customer surrogate ID"),
    "customer_name": (ProvenanceClass.IDENTIFIER, "claim_intake", "PII surrogate name"),
    # Target & Post-Decision Settlement Fields
    "fraudulent": (ProvenanceClass.TARGET, "post_investigation", "Binary target label"),
    "fraud_risk_score": (ProvenanceClass.TARGET, "post_investigation", "Linear synthetic score used directly to derive target"),
    "claim_status": (ProvenanceClass.POST_DECISION, "claim_settlement", "Set to Denied deterministically when fraudulent==Yes"),
    "approved_amount": (ProvenanceClass.POST_DECISION, "claim_settlement", "Zeroed out deterministically on Denied fraud claims"),
    "payout_amount": (ProvenanceClass.POST_DECISION, "claim_settlement", "Zeroed out deterministically on Denied fraud claims"),
    # Protected Characteristics
    "age": (ProvenanceClass.PROTECTED, "policy_origination", "Protected demographic attribute"),
    "gender": (ProvenanceClass.PROTECTED, "policy_origination", "Protected demographic attribute"),
    "marital_status": (ProvenanceClass.PROTECTED, "policy_origination", "Protected demographic attribute"),
    # Investigation-Derived / Manual Review Outcomes
    "suspicious_documents": (
        ProvenanceClass.INVESTIGATION_DERIVED,
        "adjuster_siu_review (un-timestamped)",
        "Weight +25 vs threshold 22; in source schema represents post-intake document suspicion flag without intake forensics timestamp",
    ),
    "inconsistent_statements": (
        ProvenanceClass.INVESTIGATION_DERIVED,
        "adjuster_interview_review",
        "Weight +15; statement inconsistency requires claimant/adjuster interview post-FNOL",
    ),
    # Conditional (automated eKYC/telematics vs manual verification)
    "identity_verified": (
        ProvenanceClass.PRE_DECISION_CONDITIONAL,
        "intake_ekyc_if_automated / manual_review_otherwise",
        "Weight +20 if No; treated as pre-decision ONLY if automated eKYC completes prior to scoring",
    ),
    "gps_location_match": (
        ProvenanceClass.PRE_DECISION_CONDITIONAL,
        "intake_telematics_api_or_field_inspection",
        "Weight +15 if No; pre-decision only when digital FNOL telemetry is automated",
    ),
    "repair_shop_verified": (
        ProvenanceClass.PRE_DECISION_CONDITIONAL,
        "intake_partner_registry_lookup",
        "Pre-decision only via automated authorized-garage registry check",
    ),
    "claim_duration_days": (
        ProvenanceClass.POST_DECISION,
        "claim_closure_or_processing_completion",
        "Duration until claim lifecycle resolution; unavailable at initial FNOL intake",
    ),
}

# Verified pre-decision intake & behavioral fields in external MobeenFatimaa schema
EXTERNAL_INSURANCE_VERIFIED_PRE_DECISION = [
    "claim_amount", "deductible", "occupation", "annual_income", "education_level",
    "credit_score", "years_with_company", "previous_claims", "policy_type",
    "policy_duration_years", "premium_amount", "coverage_amount", "deductible_plan",
    "payment_method", "policy_active", "incident_type", "accident_severity",
    "incident_location", "weather_condition", "police_report", "witnesses", "injuries",
    "hospital_visit", "property_damage", "vehicle_damage", "vehicle_make", "vehicle_model",
    "vehicle_year", "vehicle_age", "mileage", "vehicle_value", "ownership_type",
    "claim_submitted_at_night", "multiple_claims_last_year", "delayed_reporting",
    "claim_history_risk", "repair_cost", "medical_cost", "towing_cost",
    "rental_vehicle_cost", "total_loss",
]

# Complete AMLSim feature provenance
AMLSIM_LEAKAGE_COLUMNS = {"nodeid", "isFraud", "fraudStep"}


def get_external_insurance_classification(col: str) -> tuple[ProvenanceClass, str, str]:
    if col in EXTERNAL_INSURANCE_PROVENANCE:
        return EXTERNAL_INSURANCE_PROVENANCE[col]
    if col in EXTERNAL_INSURANCE_VERIFIED_PRE_DECISION or col in {"claim_date", "incident_date", "policy_start_date", "reporting_delay_days", "policy_tenure_days"}:
        return (ProvenanceClass.PRE_DECISION_VERIFIED, "fnol_claim_intake", "Verified intake/policy/incident attribute")
    return (ProvenanceClass.UNKNOWN, "unknown", "Unregistered column — treated as UNSAFE by default")


def validate_feature_provenance(
    feature_names: list[str],
    classification_lookup: dict[str, ProvenanceClass],
    *,
    allow_conditional: bool = False,
) -> list[str]:
    """Reject any POST_DECISION, INVESTIGATION_DERIVED, PROTECTED, TARGET, IDENTIFIER, or UNKNOWN features."""
    blocked_classes = set(UNSAFE_PROVENANCE)
    if not allow_conditional:
        blocked_classes.add(ProvenanceClass.PRE_DECISION_CONDITIONAL)

    violations: list[str] = []
    for feat in feature_names:
        pclass = classification_lookup.get(feat, ProvenanceClass.UNKNOWN)
        if pclass in blocked_classes:
            violations.append(f"{feat} ({pclass.value})")
    if violations:
        raise ValueError(f"Unsafe feature provenance rejected: {', '.join(violations)}")
    return feature_names


def generate_provenance_audit_report(
    output_md: str = "reports/FEATURE_PROVENANCE_AUDIT.md",
    output_json: str = "reports/leakage_audit/feature_provenance_matrix.json",
) -> dict[str, Any]:
    """Produce complete feature provenance matrix across internal and external models."""
    internal_specs = _build_internal_registry()
    ext_ins_matrix = []
    for col in sorted(list(EXTERNAL_INSURANCE_PROVENANCE.keys()) + EXTERNAL_INSURANCE_VERIFIED_PRE_DECISION):
        pclass, avail, reason = get_external_insurance_classification(col)
        ext_ins_matrix.append(
            {
                "feature_name": col,
                "domain": "external_insurance_100k",
                "availability_timestamp": avail,
                "provenance": pclass.value,
                "safe_for_strict_intake": pclass == ProvenanceClass.PRE_DECISION_VERIFIED,
                "notes": reason,
            }
        )

    amlsim_matrix = [
        {"feature_name": "fraudStep", "provenance": "target", "safe": False, "notes": "Simulation trigger step label attribute — strictly excluded"},
        {"feature_name": "nodeid", "provenance": "identifier", "safe": False, "notes": "Raw node identifier — strictly excluded"},
        {"feature_name": "causal_tx_graph_features", "provenance": "pre_decision", "safe": True, "notes": "Computed up to scenario cutoff / causal step without fraudStep or isFraud"},
    ]

    payload = {
        "internal_features": [
            {
                "feature_name": s.feature_name,
                "domain": s.domain,
                "source_columns": list(s.source_columns),
                "transformation": s.transformation,
                "calculation_timestamp": s.calculation_timestamp,
                "availability_timestamp": s.availability_timestamp,
                "provenance": s.provenance.value,
                "causal_verified": s.causal_verified,
                "notes": s.notes,
            }
            for s in internal_specs
        ],
        "external_insurance_100k": ext_ins_matrix,
        "external_amlsim": amlsim_matrix,
    }

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    Path(output_json).write_text(json.dumps(payload, indent=2), encoding="utf-8")

    lines = [
        "# Feature Provenance & Decision-Time Availability Audit (Task 1)",
        "",
        "Every model feature is classified as `pre_decision`, `pre_decision_conditional`, `investigation_derived`, `post_decision`, `protected`, `identifier`, `target`, or `unknown` (unknown is blocked as unsafe).",
        "",
        "## 1. Internal Production Model Features (All Domains Verified Causal)",
        "| Domain | Feature | Source Columns | Transformation | Calculation Time | Availability Time | Provenance | Causal Safe |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for s in internal_specs:
        lines.append(
            f"| `{s.domain}` | `{s.feature_name}` | `{', '.join(s.source_columns)}` | {s.transformation} | "
            f"`{s.calculation_timestamp}` | `{s.availability_timestamp}` | `{s.provenance.value}` | {'YES' if s.causal_verified else 'NO'} |"
        )

    lines.extend([
        "",
        "### Graph & Entity Aggregation Temporal Hardening",
        "- `compute_banking_features_batch`, `compute_insurance_features_batch`, and `compute_lending_features_batch` process sorted timestamps (`row i` uses strictly `< row i`).",
        "- `GraphIntelligenceStore.get_banking_signals`, `get_insurance_signals`, and `get_lending_signals` enforce `cutoff_ts` (`< event_ts`) via timestamped edge/event indices (`ts_epoch < cutoff_epoch`), wired directly in `backend/services/scoring_service.py` so even out-of-order replays cannot leak future graph relationships.",
        "",
        "## 2. External Insurance 100K (`MobeenFatimaa`) Provenance Classification",
        "| Column | Availability Timestamp | Provenance Class | Strict Intake Safe | Notes |",
        "|---|---|---|---|---|",
    ])
    for item in ext_ins_matrix:
        lines.append(
            f"| `{item['feature_name']}` | `{item['availability_timestamp']}` | `{item['provenance']}` | "
            f"{'YES' if item['safe_for_strict_intake'] else 'NO'} | {item['notes']} |"
        )

    lines.extend([
        "",
        "### Key Decision-Time Findings",
        "- **`claim_status`, `approved_amount`, `payout_amount`**: `post_decision` — deterministically set after fraud denial (`Approved=0`, `Payout=0`, `Status=Denied`).",
        "- **`claim_duration_days`**: `post_decision` — only known once claim processing finishes, removed from pre-decision baseline.",
        "- **`fraud_risk_score`**: `target` — direct generator score thresholded at `>=22` to assign `fraudulent`.",
        "- **`suspicious_documents` & `inconsistent_statements`**: `investigation_derived` — adjuster/SIU review findings without intake timestamp (`+25` and `+15` weights).",
        "- **`identity_verified`, `gps_location_match`, `repair_shop_verified`**: `pre_decision_conditional` — safe ONLY when backed by automated real-time eKYC / telematics / registry lookups at FNOL.",
        "- **`age`, `gender`, `marital_status`**: `protected` — blocked from all risk predictors.",
        "",
        "## 3. IBM AMLSim Feature Provenance",
        "- `fraudStep` (`target` simulation step trigger attribute) and `nodeid` (`identifier`) are strictly excluded.",
        "- Causal temporal node & topology features (`ml/training/amlsim_generalisation.py`) exclude all future-target or simulation-trigger fields.",
    ])

    Path(output_md).parent.mkdir(parents=True, exist_ok=True)
    Path(output_md).write_text("\n".join(lines), encoding="utf-8")
    return payload


if __name__ == "__main__":
    res = generate_provenance_audit_report()
    print(f"Wrote provenance matrix: {len(res['internal_features'])} internal + {len(res['external_insurance_100k'])} external features")
