"""Phase 1B Synthetic Data Generator & Entity Topology Diagnostics (NO model training)."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent.parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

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


PROVENANCE_CATALOG: dict[str, dict[str, dict[str, str]]] = {
    "banking": {
        "transaction_id": {"availability": "pre_decision", "source": "payment_gateway", "risk": "identifier_excluded_from_ml"},
        "timestamp": {"availability": "pre_decision", "source": "payment_gateway", "risk": "temporal_index"},
        "sender_account_token": {"availability": "pre_decision", "source": "core_banking", "risk": "entity_id_graph_only"},
        "receiver_account_token": {"availability": "pre_decision", "source": "core_banking", "risk": "entity_id_graph_only"},
        "amount": {"availability": "pre_decision", "source": "payment_payload", "risk": "clean_overlapping"},
        "currency": {"availability": "pre_decision", "source": "payment_payload", "risk": "constant_INR"},
        "transaction_type": {"availability": "pre_decision", "source": "payment_rails", "risk": "clean"},
        "payment_channel": {"availability": "pre_decision", "source": "channel_gateway", "risk": "clean"},
        "merchant_token": {"availability": "pre_decision", "source": "merchant_registry", "risk": "entity_id_graph_only"},
        "device_token": {"availability": "pre_decision", "source": "device_telemetry", "risk": "entity_id_graph_only"},
        "ip_token": {"availability": "pre_decision", "source": "network_gateway", "risk": "entity_id_graph_only"},
        "beneficiary_age": {"availability": "pre_decision", "source": "account_registry", "risk": "clean_overlapping"},
        "transaction_status": {"availability": "post_settlement", "source": "settlement_engine", "risk": "constant_COMPLETED_in_sim"},
        "is_fraud_label": {"availability": "post_investigation_target", "source": "target_label", "risk": "ground_truth_label_only"},
        "fraud_pattern": {"availability": "simulation_metadata", "source": "generator_scenario", "risk": "excluded_metadata_only"},
    },
    "insurance": {
        "claim_id": {"availability": "pre_decision", "source": "claims_intake", "risk": "identifier_excluded_from_ml"},
        "policy_token": {"availability": "pre_decision", "source": "policy_admin", "risk": "entity_id_graph_only"},
        "claimant_token": {"availability": "pre_decision", "source": "policy_admin", "risk": "entity_id_graph_only"},
        "provider_token": {"availability": "pre_decision", "source": "provider_registry", "risk": "entity_id_graph_only"},
        "agent_token": {"availability": "pre_decision", "source": "broker_registry", "risk": "entity_id_graph_only"},
        "claim_type": {"availability": "pre_decision", "source": "claims_intake", "risk": "clean"},
        "claim_amount": {"availability": "pre_decision", "source": "claims_intake", "risk": "clean_overlapping"},
        "policy_start_date": {"availability": "pre_decision", "source": "policy_admin", "risk": "clean"},
        "incident_date": {"availability": "pre_decision", "source": "claims_intake", "risk": "clean"},
        "submission_date": {"availability": "pre_decision", "source": "claims_intake", "risk": "temporal_index"},
        "payment_account_token": {"availability": "pre_decision", "source": "payout_mandate", "risk": "entity_id_graph_only"},
        "supporting_document_hashes": {"availability": "pre_decision", "source": "document_intake", "risk": "entity_id_duplicate_signal"},
        "claim_status": {"availability": "intake_status", "source": "claims_workflow", "risk": "constant_SUBMITTED_pre_decision"},
        "is_fraud_label": {"availability": "post_investigation_target", "source": "target_label", "risk": "ground_truth_label_only"},
        "fraud_pattern": {"availability": "simulation_metadata", "source": "generator_scenario", "risk": "excluded_metadata_only"},
    },
    "lending": {
        "application_id": {"availability": "pre_decision", "source": "los_intake", "risk": "identifier_excluded_from_ml"},
        "applicant_token": {"availability": "pre_decision", "source": "los_intake", "risk": "entity_id_graph_only"},
        "loan_type": {"availability": "pre_decision", "source": "los_intake", "risk": "clean"},
        "requested_amount": {"availability": "pre_decision", "source": "los_intake", "risk": "clean_overlapping"},
        "income_band": {"availability": "pre_decision", "source": "applicant_declaration", "risk": "clean"},
        "application_timestamp": {"availability": "pre_decision", "source": "los_intake", "risk": "temporal_index"},
        "device_token": {"availability": "pre_decision", "source": "device_telemetry", "risk": "entity_id_graph_only"},
        "bank_account_token": {"availability": "pre_decision", "source": "penny_drop_intake", "risk": "entity_id_graph_only"},
        "introducer_token": {"availability": "pre_decision", "source": "partner_portal", "risk": "entity_id_graph_only"},
        "document_hashes": {"availability": "pre_decision", "source": "document_intake", "risk": "entity_id_duplicate_signal"},
        "is_anomaly_label": {"availability": "post_investigation_target", "source": "target_label", "risk": "ground_truth_label_only"},
        "fraud_pattern": {"availability": "simulation_metadata", "source": "generator_scenario", "risk": "excluded_metadata_only"},
    },
}
PROVENANCE_CATALOG["hard_overlapping_banking"] = PROVENANCE_CATALOG["banking"]


FORBIDDEN_FIELDS = {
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


def _component_topology(df: pd.DataFrame, ns: list[tuple[str, str]], ycol: str) -> dict[str, Any]:
    _, comp_map, _ = compute_joint_connected_components(df, ns)
    sizes = sorted((len(v) for v in comp_map.values()), reverse=True)
    y = df[ycol].astype(int).to_numpy()
    mixed = 0
    pure_legit = 0
    pure_fraud = 0
    for idxs in comp_map.values():
        pos = int(y[idxs].sum())
        neg = len(idxs) - pos
        if pos > 0 and neg > 0:
            mixed += 1
        elif pos > 0:
            pure_fraud += 1
        else:
            pure_legit += 1
    largest = int(sizes[0]) if sizes else 0
    return {
        "total_records": len(df),
        "num_components": int(len(comp_map)),
        "isolated_size1": int(sum(1 for s in sizes if s == 1)),
        "largest_component_size": largest,
        "largest_component_pct": round(100.0 * float(largest) / max(len(df), 1), 2),
        "top_10_component_sizes": sizes[:10],
        "median_component_size": float(np.median(sizes)) if sizes else 0.0,
        "p90_component_size": float(np.percentile(sizes, 90)) if sizes else 0.0,
        "mixed_legit_and_fraud_components": int(mixed),
        "pure_legit_components": int(pure_legit),
        "pure_fraud_components": int(pure_fraud),
    }


def _entity_reuse_stats(df: pd.DataFrame, entity_cols: list[str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for col in entity_cols:
        s = df[col].dropna().astype(str)
        if s.empty:
            out[col] = {"unique": 0, "mean_reuse": 0.0, "max_reuse": 0}
            continue
        vc = s.value_counts()
        out[col] = {
            "non_null": int(len(s)),
            "unique": int(len(vc)),
            "mean_reuse": round(float(vc.mean()), 2),
            "median_reuse": float(vc.median()),
            "p95_reuse": float(np.percentile(vc.to_numpy(), 95)),
            "max_reuse": int(vc.max()),
        }
    return out


def _numeric_overlap_stats(df: pd.DataFrame, ycol: str, candidate_cols: list[str]) -> dict[str, Any]:
    y = df[ycol].astype(int).to_numpy()
    out: dict[str, Any] = {}
    for col in candidate_cols:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df[col], errors="coerce")
        valid = vals.notna()
        if valid.sum() < 20 or len(np.unique(y[valid])) < 2:
            continue
        v_leg = vals[(y == 0) & valid].to_numpy()
        v_frd = vals[(y == 1) & valid].to_numpy()
        auc = float(roc_auc_score(y[valid], vals[valid]))
        sym_auc = max(auc, 1.0 - auc)
        # Quantile overlap between P10..P90 intervals of legit and fraud
        l_lo, l_hi = float(np.percentile(v_leg, 10)), float(np.percentile(v_leg, 90))
        f_lo, f_hi = float(np.percentile(v_frd, 10)), float(np.percentile(v_frd, 90))
        inter = max(0.0, min(l_hi, f_hi) - max(l_lo, f_lo))
        union = max(l_hi, f_hi) - min(l_lo, f_lo)
        iqr_overlap = round(float(inter / union) if union > 0 else 1.0, 4)
        out[col] = {
            "univariate_roc_auc": round(sym_auc, 4),
            "p10_p90_iou": iqr_overlap,
            "legit": {
                "mean": round(float(np.mean(v_leg)), 2),
                "std": round(float(np.std(v_leg)), 2),
                "p10": round(l_lo, 2),
                "median": round(float(np.median(v_leg)), 2),
                "p90": round(l_hi, 2),
            },
            "fraud": {
                "mean": round(float(np.mean(v_frd)), 2),
                "std": round(float(np.std(v_frd)), 2),
                "p10": round(f_lo, 2),
                "median": round(float(np.median(v_frd)), 2),
                "p90": round(f_hi, 2),
            },
        }
    return out


def _domain_specific_overlap_checks(name: str, df: pd.DataFrame, ycol: str) -> dict[str, Any]:
    checks: dict[str, Any] = {}
    if name in ("banking", "hard_overlapping_banking"):
        leg = df[df[ycol] == 0]
        frd = df[df[ycol] == 1]
        checks["legit_high_value_tx_ge_50k"] = int((leg["amount"] >= 50000.0).sum())
        checks["legit_high_value_pct"] = round(100.0 * float((leg["amount"] >= 50000.0).mean()), 2)
        checks["fraud_low_value_tx_le_12k"] = int((frd["amount"] <= 12000.0).sum())
        checks["fraud_low_value_pct"] = round(100.0 * float((frd["amount"] <= 12000.0).mean()), 2)
        checks["legit_young_beneficiary_le_7d"] = int((leg["beneficiary_age"] <= 7).sum())
        checks["fraud_aged_beneficiary_ge_30d"] = int((frd["beneficiary_age"] >= 30).sum())
        # Sender daily/total degree overlap
        s_deg = df.groupby("sender_account_token").size()
        df_deg = df["sender_account_token"].map(s_deg)
        checks["legit_sender_deg_p90"] = float(np.percentile(df_deg[df[ycol] == 0], 90))
        checks["fraud_sender_deg_p10"] = float(np.percentile(df_deg[df[ycol] == 1], 10))
    elif name == "insurance":
        df = df.copy()
        df["days_to_claim"] = (pd.to_datetime(df["incident_date"]) - pd.to_datetime(df["policy_start_date"])).dt.days
        leg = df[df[ycol] == 0]
        frd = df[df[ycol] == 1]
        checks["legit_high_claim_ge_300k"] = int((leg["claim_amount"] >= 300000.0).sum())
        checks["fraud_modest_claim_le_150k"] = int((frd["claim_amount"] <= 150000.0).sum())
        checks["legit_early_claim_le_30d"] = int((leg["days_to_claim"] <= 30).sum())
        checks["fraud_seasoned_policy_claim_ge_90d"] = int((frd["days_to_claim"] >= 90).sum())
    elif name == "lending":
        leg = df[df[ycol] == 0]
        frd = df[df[ycol] == 1]
        checks["legit_high_loan_ge_800k"] = int((leg["requested_amount"] >= 800000.0).sum())
        checks["fraud_modest_loan_le_350k"] = int((frd["requested_amount"] <= 350000.0).sum())
        # Reuse of bank account / device
        dev_deg = df["device_token"].map(df.groupby("device_token").size())
        checks["legit_shared_device_ge2"] = int((dev_deg[df[ycol] == 0] >= 2).sum())
        checks["fraud_single_or_low_device_le2"] = int((dev_deg[df[ycol] == 1] <= 2).sum())
    return checks


def main() -> None:
    root = Path(__file__).resolve().parent.parent
    before_path = root / "reports" / "leakage_audit" / "phase1b_before_topology.json"
    before_data = json.loads(before_path.read_text(encoding="utf-8")) if before_path.exists() else {}

    datasets = {
        "banking": {
            "df": generate_banking_dataset(n_transactions=5000, seed=42),
            "ycol": "is_fraud_label",
            "ts_col": "timestamp",
            "seed": 42,
            "ns": [
                ("account", "sender_account_token"),
                ("account", "receiver_account_token"),
                ("device", "device_token"),
                ("ip", "ip_token"),
            ],
            "entity_cols": ["sender_account_token", "receiver_account_token", "device_token", "ip_token", "merchant_token"],
            "numeric_cols": ["amount", "beneficiary_age"],
        },
        "insurance": {
            "df": generate_insurance_claims_dataset(n_claims=2600, seed=42),
            "ycol": "is_fraud_label",
            "ts_col": "submission_date",
            "seed": 42,
            "ns": [
                ("claimant", "claimant_token"),
                ("provider", "provider_token"),
                ("agent", "agent_token"),
                ("payment", "payment_account_token"),
            ],
            "entity_cols": ["claimant_token", "policy_token", "provider_token", "agent_token", "payment_account_token", "supporting_document_hashes"],
            "numeric_cols": ["claim_amount"],
        },
        "lending": {
            "df": generate_lending_dataset(n_apps=2600, seed=42),
            "ycol": "is_anomaly_label",
            "ts_col": "application_timestamp",
            "seed": 42,
            "ns": [
                ("applicant", "applicant_token"),
                ("device", "device_token"),
                ("bank", "bank_account_token"),
                ("introducer", "introducer_token"),
            ],
            "entity_cols": ["applicant_token", "device_token", "bank_account_token", "introducer_token", "document_hashes"],
            "numeric_cols": ["requested_amount"],
        },
        "hard_overlapping_banking": {
            "df": generate_hard_overlapping_banking(n_transactions=4000, seed=101),
            "ycol": "is_fraud_label",
            "ts_col": "timestamp",
            "seed": 101,
            "ns": [
                ("account", "sender_account_token"),
                ("account", "receiver_account_token"),
                ("device", "device_token"),
                ("ip", "ip_token"),
            ],
            "entity_cols": ["sender_account_token", "receiver_account_token", "device_token", "ip_token"],
            "numeric_cols": ["amount", "beneficiary_age"],
        },
    }

    # Add derived temporal pre-decision features for overlap inspection in insurance
    ins_df = datasets["insurance"]["df"].copy()
    ins_df["policy_to_incident_days"] = (
        pd.to_datetime(ins_df["incident_date"]) - pd.to_datetime(ins_df["policy_start_date"])
    ).dt.days
    ins_df["incident_to_submit_days"] = (
        pd.to_datetime(ins_df["submission_date"]) - pd.to_datetime(ins_df["incident_date"])
    ).dt.days
    datasets["insurance"]["df_derived"] = ins_df
    datasets["insurance"]["numeric_cols"] = ["claim_amount", "policy_to_incident_days", "incident_to_submit_days"]

    # Add sender tx degree as structural numeric inspection feature in banking / hard banking
    for bkey in ("banking", "hard_overlapping_banking"):
        bdf = datasets[bkey]["df"].copy()
        bdf["sender_tx_degree"] = bdf["sender_account_token"].map(bdf.groupby("sender_account_token").size())
        bdf["receiver_tx_degree"] = bdf["receiver_account_token"].map(bdf.groupby("receiver_account_token").size())
        datasets[bkey]["df_derived"] = bdf
        datasets[bkey]["numeric_cols"] = ["amount", "beneficiary_age", "sender_tx_degree", "receiver_tx_degree"]

    # Add degree metrics for lending
    ldf = datasets["lending"]["df"].copy()
    ldf["introducer_degree"] = ldf["introducer_token"].map(ldf.groupby("introducer_token").size())
    ldf["device_degree"] = ldf["device_token"].map(ldf.groupby("device_token").size())
    datasets["lending"]["df_derived"] = ldf
    datasets["lending"]["numeric_cols"] = ["requested_amount", "introducer_degree", "device_degree"]

    report: dict[str, Any] = {"generator_seeds": {"banking": 42, "insurance": 42, "lending": 42, "hard_overlapping_banking": 101}, "domains": {}}

    for name, cfg in datasets.items():
        df = cfg["df"]
        ycol = cfg["ycol"]
        forbidden_present = sorted(FORBIDDEN_FIELDS.intersection(set(df.columns)))

        after_topo = _component_topology(df, cfg["ns"], ycol)
        iso_res = split_by_joint_entity_components(
            df,
            entity_namespaces=cfg["ns"],
            label_col=ycol,
            ts_col=cfg["ts_col"],
            train_frac=0.60,
            val_frac=0.20,
            test_frac=0.20,
            seed=42,
        )

        # Extra cross-partition overlap check across ALL entity_cols (including policy_token, hashes, merchants)
        parts = iso_res["partitions"]
        extra_overlap: dict[str, int] = {}
        for ecol in cfg["entity_cols"]:
            sets = {p: set(sub[ecol].dropna().astype(str)) for p, sub in parts.items()}
            ov_count = len(sets["train"] & sets["val"]) + len(sets["train"] & sets["test"]) + len(sets["val"] & sets["test"])
            extra_overlap[ecol] = ov_count

        df_eval = cfg.get("df_derived", df)
        num_stats = _numeric_overlap_stats(df_eval, ycol, cfg["numeric_cols"])
        max_univar_auc = max((v["univariate_roc_auc"] for v in num_stats.values()), default=0.5)

        pat_col = "fraud_pattern" if "fraud_pattern" in df.columns else ("anomaly_pattern" if "anomaly_pattern" in df.columns else None)
        patterns = {str(k): int(v) for k, v in df[pat_col].value_counts().items()} if pat_col else {}

        report["domains"][name] = {
            "total_records": len(df),
            "positive_count": int(df[ycol].sum()),
            "negative_count": int((df[ycol] == 0).sum()),
            "positive_pct": round(100.0 * float(df[ycol].mean()), 2),
            "forbidden_fields_present": forbidden_present,
            "before_topology": before_data.get(name),
            "after_topology": after_topo,
            "isolation_result": {
                "status": iso_res["status"],
                "viable": iso_res["viable"],
                "block_reasons": iso_res["block_reasons"],
                "component_split_violations": iso_res["component_split_violations"],
                "overlap_matrix": iso_res["overlap_matrix"],
                "all_entity_cols_overlap": extra_overlap,
                "class_distribution": iso_res["class_distribution"],
            },
            "entity_reuse": _entity_reuse_stats(df, cfg["entity_cols"]),
            "fraud_pattern_distribution": patterns,
            "feature_distributions_and_overlap": num_stats,
            "max_univariate_roc_auc": round(max_univar_auc, 4),
            "domain_overlap_checks": _domain_specific_overlap_checks(name, df, ycol),
            "feature_provenance": PROVENANCE_CATALOG[name],
        }

    # Chronological audit preservation
    with tempfile.TemporaryDirectory() as tmpdir:
        chrono_audit = run_leakage_audit(output_dir=tmpdir)
    report["chronological_60_20_20_audit"] = {
        sec: {col: vals["fraud_entity_overlap"] for col, vals in chrono_audit[sec].items()}
        for sec in ("banking_fraud_overlap", "insurance_fraud_overlap", "lending_anomaly_overlap")
    }

    out_path = root / "reports" / "leakage_audit" / "phase1b_diagnostics.json"
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"WROTE {out_path}")
    for name, d in report["domains"].items():
        iso = d["isolation_result"]
        topo = d["after_topology"]
        print(
            f"[{name}] status={iso['status']} comps={topo['num_components']} "
            f"largest={topo['largest_component_size']} ({topo['largest_component_pct']}%) "
            f"mixed={topo['mixed_legit_and_fraud_components']} "
            f"max_ov={iso['overlap_matrix']['max_cross_partition_overlap']} "
            f"extra_ov={iso['all_entity_cols_overlap']} "
            f"max_uni_auc={d['max_univariate_roc_auc']} "
            f"dist={{tr:{iso['class_distribution']['train']['pos']}/{iso['class_distribution']['train']['total']}({iso['class_distribution']['train']['pos_pct']}%), "
            f"va:{iso['class_distribution']['val']['pos']}/{iso['class_distribution']['val']['total']}({iso['class_distribution']['val']['pos_pct']}%), "
            f"te:{iso['class_distribution']['test']['pos']}/{iso['class_distribution']['test']['total']}({iso['class_distribution']['test']['pos_pct']}%)}}"
        )
    print("Chronological fraud_entity_overlap:", json.dumps(report["chronological_60_20_20_audit"]))


if __name__ == "__main__":
    main()
