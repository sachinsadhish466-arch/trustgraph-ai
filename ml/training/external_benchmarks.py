"""External independent dataset validation benchmarks (IBM AMLSim, External Insurance, FreeInsurance Sample)."""

from datetime import datetime, timezone
import json
from pathlib import Path
import re
from typing import Any

import lightgbm as lgb
import networkx as nx
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
import xgboost as xgb

from ml.evaluation.metrics import (
    check_promotion_gate,
    compute_classification_metrics,
    tune_threshold_on_validation,
)


def _extract_amlsim_node_features(scenario_dir: Path) -> tuple[pd.DataFrame, np.ndarray]:
    """Build node-level structural, velocity, and flow features from an IBM AMLSim scenario."""
    nodes = pd.read_csv(scenario_dir / "nodes.csv")
    tx = pd.read_csv(scenario_dir / "transactions.csv")

    # Inbound & outbound aggregations
    in_grp = tx.groupby("targetNodeId").agg(
        in_degree=("value", "count"),
        unique_in_senders=("sourceNodeId", "nunique"),
        total_in_val=("value", "sum"),
        mean_in_val=("value", "mean"),
        max_in_val=("value", "max"),
        in_time_min=("time", "min"),
        in_time_max=("time", "max"),
    )
    out_grp = tx.groupby("sourceNodeId").agg(
        out_degree=("value", "count"),
        unique_out_receivers=("targetNodeId", "nunique"),
        total_out_val=("value", "sum"),
        mean_out_val=("value", "mean"),
        max_out_val=("value", "max"),
        out_time_min=("time", "min"),
        out_time_max=("time", "max"),
    )

    # Burstiness: max transactions per node in any single step
    in_burst = tx.groupby(["targetNodeId", "time"]).size().groupby(level=0).max().rename("max_in_per_step")
    out_burst = tx.groupby(["sourceNodeId", "time"]).size().groupby(level=0).max().rename("max_out_per_step")

    # Graph PageRank & 2-hop reciprocity
    g = nx.DiGraph()
    g.add_nodes_from(nodes["nodeid"].tolist())
    edge_weights = tx.groupby(["sourceNodeId", "targetNodeId"])["value"].sum().reset_index()
    for row in edge_weights.itertuples(index=False):
        g.add_edge(int(row.sourceNodeId), int(row.targetNodeId), weight=float(row.value))

    pr = nx.pagerank(g, alpha=0.85, max_iter=50)
    pr_series = pd.Series(pr, name="pagerank")

    # 2-hop / 3-hop cycle indicator per node
    cycle_flag = {}
    for nid in g.nodes():
        has_cyc = 0
        succ = set(g.successors(nid))
        for s1 in list(succ)[:25]:
            if nid in g.successors(s1):
                has_cyc = 1
                break
            for s2 in list(g.successors(s1))[:15]:
                if g.has_edge(s2, nid):
                    has_cyc = 1
                    break
            if has_cyc:
                break
        cycle_flag[nid] = has_cyc
    cyc_series = pd.Series(cycle_flag, name="short_cycle_flag")

    feat = nodes[["nodeid", "init_balance"]].set_index("nodeid")
    feat = feat.join(in_grp).join(out_grp).join(in_burst).join(out_burst).join(pr_series).join(cyc_series).fillna(0.0)

    feat["in_out_deg_ratio"] = feat["in_degree"] / np.maximum(feat["out_degree"], 1.0)
    feat["in_out_val_ratio"] = feat["total_in_val"] / np.maximum(feat["total_out_val"], 1.0)
    feat["net_flow_ratio"] = (feat["total_in_val"] - feat["total_out_val"]) / np.maximum(
        feat["total_in_val"] + feat["total_out_val"], 1.0
    )
    feat["in_span"] = np.maximum(feat["in_time_max"] - feat["in_time_min"], 0.0)
    feat["out_span"] = np.maximum(feat["out_time_max"] - feat["out_time_min"], 0.0)
    feat["log_total_in"] = np.log1p(feat["total_in_val"])
    feat["log_total_out"] = np.log1p(feat["total_out_val"])
    feat["log_init_bal"] = np.log1p(np.maximum(feat["init_balance"], 0.0))

    drop_raw = ["in_time_min", "in_time_max", "out_time_min", "out_time_max", "init_balance"]
    X = feat.drop(columns=drop_raw).reset_index(drop=True)
    y = nodes["isFraud"].to_numpy(dtype=int)
    return X, y


def _sanitize_feature_names(columns: list[Any]) -> list[str]:
    """Replace non-alphanumeric characters rejected by LightGBM/XGBoost JSON feature parsers."""
    seen: dict[str, int] = {}
    cleaned: list[str] = []
    for idx, col in enumerate(columns):
        base = re.sub(r"[^A-Za-z0-9_]+", "_", str(col)).strip("_") or f"feat_{idx}"
        count = seen.get(base, 0)
        seen[base] = count + 1
        cleaned.append(base if count == 0 else f"{base}_{count}")
    return cleaned


def _encode_chronological_splits(
    df_sub: pd.DataFrame,
    cols: list[str],
    tr_e: int,
    va_e: int,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Fit dummy encoding solely on the training split and align val/test columns cleanly."""
    X_tr = pd.get_dummies(df_sub.iloc[:tr_e][cols], drop_first=True, dtype=float)
    X_tr.columns = _sanitize_feature_names(list(X_tr.columns))
    train_cols = list(X_tr.columns)

    X_va = pd.get_dummies(df_sub.iloc[tr_e:va_e][cols], drop_first=True, dtype=float)
    X_va.columns = _sanitize_feature_names(list(X_va.columns))
    X_va = X_va.reindex(columns=train_cols, fill_value=0.0)

    X_te = pd.get_dummies(df_sub.iloc[va_e:][cols], drop_first=True, dtype=float)
    X_te.columns = _sanitize_feature_names(list(X_te.columns))
    X_te = X_te.reindex(columns=train_cols, fill_value=0.0)
    return X_tr, X_va, X_te


def _evaluate_models_on_splits(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    X_val: pd.DataFrame,
    y_val: np.ndarray,
    X_test: pd.DataFrame,
    y_test: np.ndarray,
) -> dict[str, Any]:
    safe_cols = _sanitize_feature_names(list(X_train.columns))
    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()
    X_train.columns = safe_cols
    X_val.columns = safe_cols
    X_test.columns = safe_cols

    pos = max(int((y_train == 1).sum()), 1)
    neg = max(int((y_train == 0).sum()), 1)
    scale_pos = neg / pos

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_train)
    X_va_sc = scaler.transform(X_val)
    X_te_sc = scaler.transform(X_test)

    models_out: dict[str, Any] = {}

    lr = LogisticRegression(C=1.0, class_weight="balanced", max_iter=500, random_state=42)
    lr.fit(X_tr_sc, y_train)
    t_lr = tune_threshold_on_validation(y_val, lr.predict_proba(X_va_sc)[:, 1])
    models_out["logistic_regression"] = compute_classification_metrics(y_test, lr.predict_proba(X_te_sc)[:, 1], threshold=t_lr)

    rf = RandomForestClassifier(n_estimators=160, max_depth=10, class_weight="balanced", random_state=42, n_jobs=-1)
    rf.fit(X_train, y_train)
    t_rf = tune_threshold_on_validation(y_val, rf.predict_proba(X_val)[:, 1])
    models_out["random_forest"] = compute_classification_metrics(y_test, rf.predict_proba(X_test)[:, 1], threshold=t_rf)

    xgbc = xgb.XGBClassifier(
        n_estimators=180, max_depth=5, learning_rate=0.07, scale_pos_weight=scale_pos,
        eval_metric="logloss", random_state=42, n_jobs=4
    )
    xgbc.fit(X_train, y_train)
    t_xgb = tune_threshold_on_validation(y_val, xgbc.predict_proba(X_val)[:, 1])
    models_out["xgboost"] = compute_classification_metrics(y_test, xgbc.predict_proba(X_test)[:, 1], threshold=t_xgb)

    lgbc = lgb.LGBMClassifier(
        n_estimators=200, num_leaves=31, learning_rate=0.06, class_weight="balanced", random_state=42, verbose=-1
    )
    lgbc.fit(X_train, y_train)
    p_val_lgb = lgbc.predict_proba(X_val)[:, 1]
    t_lgb = tune_threshold_on_validation(y_val, p_val_lgb)
    p_test_lgb = lgbc.predict_proba(X_test)[:, 1]
    models_out["lightgbm"] = compute_classification_metrics(y_test, p_test_lgb, threshold=t_lgb)

    gate_ok, gate_reasons = check_promotion_gate(models_out["lightgbm"])
    return {
        "split_sizes": {"train": len(X_train), "validation": len(X_val), "test": len(X_test)},
        "positive_rate_test": round(float(y_test.mean()), 4),
        "promotion_gate_passed": gate_ok,
        "promotion_gate_reasons": gate_reasons,
        "comparisons": models_out,
    }


def run_external_benchmarks(output_path: str = "reports/leakage_audit/external_benchmarks.json") -> dict[str, Any]:
    """Run leakage-free benchmarks on IBM AMLSim, MobeenFatimaa Insurance 100K, and FreeInsurance100M sample."""
    results: dict[str, Any] = {"evaluated_at": datetime.now(timezone.utc).isoformat()}

    # 1. IBM AMLSim Cross-Scenario Graph Benchmark (Train=20K_cycle200, Val=20K_fanin200, Test=unseen 20K_fanin200cycle200)
    amlsim_base = Path("data/raw/banking/amlsim")
    if (amlsim_base / "20K_cycle200").exists() and (amlsim_base / "20K_fanin200").exists() and (amlsim_base / "20K_fanin200cycle200").exists():
        X_tr, y_tr = _extract_amlsim_node_features(amlsim_base / "20K_cycle200")
        X_va, y_va = _extract_amlsim_node_features(amlsim_base / "20K_fanin200")
        X_te, y_te = _extract_amlsim_node_features(amlsim_base / "20K_fanin200cycle200")
        # Also evaluate combined train (half of cycle+fanin) vs unseen 20K_fanin200cycle200
        X_comb = pd.concat([X_tr, X_va.iloc[:10000]], ignore_index=True)
        y_comb = np.concatenate([y_tr, y_va[:10000]])
        results["ibm_amlsim_cross_network"] = _evaluate_models_on_splits(
            X_comb, y_comb, X_va.iloc[10000:], y_va[10000:], X_te, y_te
        )

    # 2. MobeenFatimaa Insurance 100K (Leakage-Free Pre-Decision + Hardened Ablation)
    ins_pq = Path("data/raw/insurance/generated/insurance_claims_100k.parquet")
    if ins_pq.exists():
        df = pd.read_parquet(ins_pq).sort_values("claim_date").reset_index(drop=True)
        y = (df["fraudulent"] == "Yes").astype(int).to_numpy()

        # Strictly exclude post-decision leakage, target score, IDs, and protected attributes
        drop_cols = {
            "claim_id", "policy_id", "customer_id", "customer_name", "claim_date", "incident_date", "policy_start_date",
            "claim_status", "approved_amount", "payout_amount", "fraud_risk_score", "fraudulent",
            "age", "gender", "marital_status",
        }
        pre_decision_cols = [c for c in df.columns if c not in drop_cols]
        n = len(df)
        tr_e, va_e = int(n * 0.6), int(n * 0.8)
        X_tr_p, X_va_p, X_te_p = _encode_chronological_splits(df, pre_decision_cols, tr_e, va_e)
        results["external_insurance_100k_pre_decision"] = _evaluate_models_on_splits(
            X_tr_p, y[:tr_e], X_va_p, y[tr_e:va_e], X_te_p, y[va_e:]
        )

        # Hardened ablation: also strip explicit document/statement review flags
        hard_drop = drop_cols | {"suspicious_documents", "inconsistent_statements", "identity_verified"}
        hard_cols = [c for c in df.columns if c not in hard_drop]
        X_tr_h, X_va_h, X_te_h = _encode_chronological_splits(df, hard_cols, tr_e, va_e)
        results["external_insurance_100k_hardened_ablation"] = _evaluate_models_on_splits(
            X_tr_h, y[:tr_e], X_va_h, y[tr_e:va_e], X_te_h, y[va_e:]
        )

    # 3. FreeInsuranceClaims100M 2,000-row sample
    free_pq = Path("data/samples/free_insurance_100m/sample_2000.parquet")
    if free_pq.exists():
        fdf = pd.read_parquet(free_pq).sort_values("claim_filed_date").reset_index(drop=True)
        y_f = fdf["is_fraud_flagged_ground_truth"].astype(int).to_numpy()
        fdf["report_delay_days"] = (
            pd.to_datetime(fdf["claim_filed_date"]) - pd.to_datetime(fdf["incident_date"])
        ).dt.total_seconds().fillna(0.0) / 86400.0
        keep = ["claim_type", "state", "policyholder_tenure_years", "previous_claims_count", "claim_amount", "deductible", "report_delay_days"]
        nf = len(fdf)
        t1, t2 = int(nf * 0.6), int(nf * 0.8)
        X_tr_f, X_va_f, X_te_f = _encode_chronological_splits(fdf, keep, t1, t2)
        results["free_insurance_sample_2k"] = _evaluate_models_on_splits(
            X_tr_f, y_f[:t1], X_va_f, y_f[t1:t2], X_te_f, y_f[t2:]
        )

    # 4. Split-Isolated Unseen-Network Holdout Check on Saved Production Bundles (seed=42)
    try:
        import joblib
        from database.seed.generators import (
            generate_banking_dataset,
            generate_insurance_claims_dataset,
            generate_lending_dataset,
        )
        from ml.features.banking import compute_banking_features_batch
        from ml.features.insurance import compute_insurance_features_batch
        from ml.features.lending import compute_lending_features_batch
        from ml.rules import rules_only_predict_proba

        bank_df = generate_banking_dataset(n_transactions=5000, seed=42)
        ins_df = generate_insurance_claims_dataset(n_claims=2600, seed=42)
        loan_df = generate_lending_dataset(n_apps=2600, seed=42)

        isolated_specs = [
            ("banking_fraud", bank_df, compute_banking_features_batch, "is_fraud_label"),
            (
                "money_mule",
                bank_df,
                compute_banking_features_batch,
                lambda d: d["fraud_pattern"].isin(["money_mule_fan_in_out", "circular_layering"]).astype(int),
            ),
            ("insurance_fraud", ins_df, compute_insurance_features_batch, "is_fraud_label"),
            ("duplicate_claims", ins_df, compute_insurance_features_batch, "is_duplicate_label"),
            ("lending_anomaly", loan_df, compute_lending_features_batch, "is_anomaly_label"),
        ]
        isolated_out: dict[str, Any] = {}
        artifacts_dir = Path("ml/artifacts")
        for task_name, raw_df, feat_fn, label_spec in isolated_specs:
            matches = sorted(artifacts_dir.glob(f"{task_name}_v*.joblib"))
            if not matches:
                continue
            bundle = joblib.load(matches[-1])
            te_start = int(len(raw_df) * 0.8)
            te_df = raw_df.iloc[te_start:].reset_index(drop=True)
            X_te_iso = feat_fn(te_df)
            y_te_iso = (
                label_spec(te_df).to_numpy(dtype=int)
                if callable(label_spec)
                else te_df[label_spec].to_numpy(dtype=int)
            )
            cal_p = bundle["calibrator"].predict(bundle["lgb_model"].predict_proba(X_te_iso)[:, 1])
            xgb_p = bundle["xgb_model"].predict_proba(X_te_iso)[:, 1]
            rules_p = rules_only_predict_proba(X_te_iso, bundle["domain"])
            raw_iso = -bundle["iso_forest"].decision_function(bundle["scaler"].transform(X_te_iso))
            iso_norm = np.clip((raw_iso - bundle["iso_min"]) / bundle["iso_span"], 0.0, 1.0)
            hybrid_p = np.clip(0.60 * cal_p + 0.25 * xgb_p + 0.10 * rules_p + 0.05 * iso_norm, 0.0, 1.0)
            metrics = compute_classification_metrics(y_te_iso, hybrid_p, threshold=bundle["threshold"])
            gate_ok, gate_reasons = check_promotion_gate(metrics)
            isolated_out[task_name] = {
                "split_size": len(te_df),
                "gate_passed": gate_ok,
                "gate_reasons": gate_reasons,
                "metrics": metrics,
            }
        results["split_isolated_unseen_network"] = isolated_out
    except Exception as exc:
        results["split_isolated_unseen_network_error"] = str(exc)

    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_external_benchmarks()
    compact = {
        k: {
            "gate_passed": v["promotion_gate_passed"],
            "lgb_acc": v["comparisons"]["lightgbm"]["accuracy"],
            "lgb_f1": v["comparisons"]["lightgbm"]["f1_score"],
            "lgb_roc_auc": v["comparisons"]["lightgbm"]["roc_auc"],
            "pos_rate": v["positive_rate_test"],
        }
        for k, v in summary.items()
        if isinstance(v, dict) and "comparisons" in v
    }
    if "split_isolated_unseen_network" in summary:
        compact["split_isolated_unseen_network"] = {
            t: {
                "gate_passed": m["gate_passed"],
                "acc": m["metrics"]["accuracy"],
                "f1": m["metrics"]["f1_score"],
            }
            for t, m in summary["split_isolated_unseen_network"].items()
        }
    print(json.dumps(compact, indent=2))
