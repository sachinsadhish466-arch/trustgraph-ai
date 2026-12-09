"""Phase 1 Section 5 Regression Tests (Tests A-J): Joint Multi-Entity Connected-Component Isolation."""

from datetime import datetime, timedelta, timezone

import numpy as np
import pandas as pd

from database.seed.generators import generate_banking_dataset
from ml.evaluation.entity_isolation import (
    compute_joint_connected_components,
    compute_overlap_matrix,
    split_by_joint_entity_components,
)
from scripts.run_leakage_audit import run_leakage_audit


BANKING_NAMESPACES = [
    ("account", "sender_account_token"),
    ("account", "receiver_account_token"),
    ("device", "device_token"),
    ("ip", "ip_token"),
]


def _make_multi_component_banking_fixture(n_clusters: int = 36, seed: int = 7) -> pd.DataFrame:
    """Create a synthetic fixture with N completely disconnected entity clusters (mixed fraud/legit clusters)."""
    rng = np.random.default_rng(seed)
    base_ts = datetime(2026, 9, 1, 8, 0, tzinfo=timezone.utc)
    rows = []
    tx_i = 1
    for c in range(n_clusters):
        is_fraud_cluster = 1 if (c % 5 == 0) else 0
        # Multi-hop & shared device/ip within cluster c only (disjoint across clusters)
        s0, s1 = f"c{c}_s0", f"c{c}_s1"
        r0, r1 = f"c{c}_r0", f"c{c}_r1"
        dev, ip = f"c{c}_dev", f"c{c}_ip"
        for k in range(4):
            rows.append({
                "transaction_id": f"tx_fix_{tx_i:05d}",
                "timestamp": base_ts + timedelta(hours=c * 3 + k),
                "sender_account_token": s0 if k % 2 == 0 else s1,
                "receiver_account_token": r0 if k < 2 else r1,
                "device_token": dev,
                "ip_token": ip,
                "amount": float(rng.uniform(5000, 95000)),
                "is_fraud_label": is_fraud_cluster,
            })
            tx_i += 1
        # Bridge s1 as receiver from r0 within SAME cluster
        rows.append({
            "transaction_id": f"tx_fix_{tx_i:05d}",
            "timestamp": base_ts + timedelta(hours=c * 3 + 5),
            "sender_account_token": r0,
            "receiver_account_token": s1,
            "device_token": dev,
            "ip_token": ip,
            "amount": 12000.0,
            "is_fraud_label": is_fraud_cluster,
        })
        tx_i += 1
    return pd.DataFrame(rows)


def test_tests_a_b_c_d_joint_four_dimension_zero_overlap():
    """Tests A-D: Zero cross-partition overlap across sender, receiver, device, and IP."""
    df = _make_multi_component_banking_fixture(n_clusters=40)
    res = split_by_joint_entity_components(
        df, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=42
    )
    assert res["status"] == "PASS"
    assert res["viable"] is True
    cols_ov = res["overlap_matrix"]["columns"]
    # Test A: Sender isolation
    assert cols_ov["sender_account_token"]["train_or_val_vs_test_all"] == 0
    assert cols_ov["sender_account_token"]["train_val_all"] == 0
    # Test B: Receiver isolation
    assert cols_ov["receiver_account_token"]["train_or_val_vs_test_all"] == 0
    assert cols_ov["receiver_account_token"]["train_val_all"] == 0
    # Test C: Device isolation
    assert cols_ov["device_token"]["train_or_val_vs_test_all"] == 0
    assert cols_ov["device_token"]["train_val_all"] == 0
    # Test D: IP isolation
    assert cols_ov["ip_token"]["train_or_val_vs_test_all"] == 0
    assert cols_ov["ip_token"]["train_val_all"] == 0


def test_test_e_cross_dimensional_bridging_stays_isolated():
    """Test E: Sender-to-receiver chains + shared device/IP bridges cannot cross partitions."""
    base_ts = datetime(2026, 9, 1, 10, 0, tzinfo=timezone.utc)
    # Cluster 0 has a 4-row cross-dimensional chain: acct_A -> acct_B -> acct_C -(dev)-> acct_D -(ip)-> acct_E
    bridged = [
        {"transaction_id": "t0", "timestamp": base_ts, "sender_account_token": "acct_A", "receiver_account_token": "acct_B", "device_token": "dev_x", "ip_token": "ip_x", "is_fraud_label": 1},
        {"transaction_id": "t1", "timestamp": base_ts + timedelta(minutes=1), "sender_account_token": "acct_B", "receiver_account_token": "acct_C", "device_token": "dev_y", "ip_token": "ip_y", "is_fraud_label": 1},
        {"transaction_id": "t2", "timestamp": base_ts + timedelta(minutes=2), "sender_account_token": "acct_D", "receiver_account_token": "acct_Z", "device_token": "dev_y", "ip_token": "ip_w", "is_fraud_label": 1},
        {"transaction_id": "t3", "timestamp": base_ts + timedelta(minutes=3), "sender_account_token": "acct_E", "receiver_account_token": "acct_Q", "device_token": "dev_q", "ip_token": "ip_w", "is_fraud_label": 1},
    ]
    # Add 20 independent clusters so 3 splits exist cleanly
    other = _make_multi_component_banking_fixture(n_clusters=24).to_dict(orient="records")
    df = pd.DataFrame(bridged + other)

    res = split_by_joint_entity_components(
        df, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=99
    )
    assert res["overlap_matrix"]["max_cross_partition_overlap"] == 0
    assert res["overlap_matrix"]["columns"]["_namespace_account_cross_role"]["train_or_val_vs_test_all"] == 0
    # Verify t0..t3 all landed in the SAME partition
    found_parts = [
        p for p, sub in res["partitions"].items()
        if any(tid in set(sub["transaction_id"]) for tid in ("t0", "t1", "t2", "t3"))
    ]
    assert len(found_parts) == 1
    assert {"t0", "t1", "t2", "t3"}.issubset(set(res["partitions"][found_parts[0]]["transaction_id"]))


def test_test_f_connected_component_integrity():
    """Test F: Zero connected components split across multiple partitions."""
    df = _make_multi_component_banking_fixture(n_clusters=30)
    row_cids, comps, _ = compute_joint_connected_components(df, BANKING_NAMESPACES)
    assert len(comps) == 30

    res = split_by_joint_entity_components(
        df, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=42
    )
    assert res["component_split_violations"] == 0
    tx_to_part = {
        tid: pname
        for pname, sub in res["partitions"].items()
        for tid in sub["transaction_id"].tolist()
    }
    for cid, idxs in comps.items():
        parts_for_comp = {tx_to_part[df.iloc[i]["transaction_id"]] for i in idxs}
        assert len(parts_for_comp) == 1, f"Component {cid} split across {parts_for_comp}"


def test_test_g_null_and_missing_identifiers_safe():
    """Test G: Null/NaN/blank device or IP identifiers never collapse unrelated records."""
    rows = []
    null_vals = [None, np.nan, "", "   "]
    for i in range(20):
        rows.append({
            "transaction_id": f"tx_null_{i:02d}",
            "sender_account_token": f"s_indep_{i:02d}",
            "receiver_account_token": f"r_indep_{i:02d}",
            "device_token": null_vals[i % len(null_vals)],
            "ip_token": null_vals[(i + 1) % len(null_vals)],
            "is_fraud_label": 1 if i % 4 == 0 else 0,
        })
    df = pd.DataFrame(rows)
    _, comps, entity_counts = compute_joint_connected_components(df, BANKING_NAMESPACES)
    # All 20 records must stay 20 distinct components despite shared null device/ip values
    assert len(comps) == 20
    assert "device" not in entity_counts or entity_counts["device"] == 0
    assert "ip" not in entity_counts or entity_counts["ip"] == 0


def test_test_h_reproducibility():
    """Test H: Fixed seed and dataset produce byte-identical partitions."""
    df = _make_multi_component_banking_fixture(n_clusters=35)
    r1 = split_by_joint_entity_components(
        df, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=42
    )
    r2 = split_by_joint_entity_components(
        df, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=42
    )
    for p in ("train", "val", "test"):
        assert r1["partitions"][p]["transaction_id"].tolist() == r2["partitions"][p]["transaction_id"].tolist()
    assert r1["class_distribution"] == r2["class_distribution"]


def test_test_i_class_distribution_and_safe_failure_on_giant_component():
    """Test I: Report class distributions cleanly, pass on reconstructed multi-cohort banking, and fail safely (BLOCKED) on giant-component collapse."""
    # Viable balanced fixture -> PASS
    df_ok = _make_multi_component_banking_fixture(n_clusters=36)
    res_ok = split_by_joint_entity_components(
        df_ok, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=42
    )
    assert res_ok["status"] == "PASS"
    for p in ("train", "val", "test"):
        assert res_ok["class_distribution"][p]["pos"] > 0
        assert res_ok["class_distribution"][p]["neg"] > 0

    # Phase 1B reconstructed generate_banking_dataset(5000, seed=42): independent multi-cohort topology -> PASS
    bank_real = generate_banking_dataset(n_transactions=5000, seed=42)
    res_real = split_by_joint_entity_components(
        bank_real, entity_namespaces=BANKING_NAMESPACES, label_col="is_fraud_label", ts_col="timestamp", seed=42
    )
    assert res_real["overlap_matrix"]["max_cross_partition_overlap"] == 0
    assert res_real["largest_component_size"] < 1250
    assert res_real["viable"] is True
    assert res_real["status"] == "PASS"

    # Explicit giant-component stress fixture (all negatives glued by 1 shared global IP) -> must still fail safely as BLOCKED!
    giant_rows = [
        {
            "transaction_id": f"gtx_{i}",
            "timestamp": f"2026-09-01T00:{i%60:02d}:00+00:00",
            "sender_account_token": f"gs_{i}",
            "receiver_account_token": f"gr_{i}",
            "device_token": f"gd_{i}",
            "ip_token": "GLOBAL_GLUE_IP",
            "is_fraud_label": 0,
        }
        for i in range(120)
    ] + [
        {
            "transaction_id": f"ftx_{i}",
            "timestamp": f"2026-09-02T00:{i%60:02d}:00+00:00",
            "sender_account_token": f"fs_{i//4}",
            "receiver_account_token": f"fr_{i//10}",
            "device_token": f"fd_{i//4}",
            "ip_token": f"fip_{i//10}",
            "is_fraud_label": 1,
        }
        for i in range(30)
    ]
    res_giant = split_by_joint_entity_components(
        pd.DataFrame(giant_rows),
        entity_namespaces=BANKING_NAMESPACES,
        label_col="is_fraud_label",
        ts_col="timestamp",
        seed=42,
    )
    assert res_giant["overlap_matrix"]["max_cross_partition_overlap"] == 0
    assert res_giant["largest_component_size"] == 120
    assert res_giant["viable"] is False
    assert res_giant["status"] == "BLOCKED"


def test_test_j_chronological_split_regression_protection(tmp_path):
    """Test J: Original chronological 60/20/20 split maintains 0 fraud-entity overlap."""
    audit = run_leakage_audit(output_dir=str(tmp_path))
    for sec in ("banking_fraud_overlap", "insurance_fraud_overlap", "lending_anomaly_overlap"):
        for col, stats in audit[sec].items():
            assert stats["fraud_entity_overlap"] == 0, f"Chronological regression in {sec}.{col}"
