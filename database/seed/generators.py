"""Deterministic, realistic synthetic data generators for Banking, Insurance, and Lending.

Phase 1B Multi-Community Architecture:
- Allocates independent entity sub-communities (cohorts) across Train (Days 0-36),
  Validation (Days 36-48), and Test (Days 48-60) so connected components reflect
  realistic local/household/business/ring boundaries without collapsing into a global
  single giant component.
- Supports pure legitimate cohorts, mixed legitimate+fraud cohorts, and isolated
  fraud-ring cohorts so component isolation preserves both classes in every partition
  with ZERO cross-partition entity overlap.
- Overlapping legitimate & fraudulent feature distributions prevent single-feature shortcuts.
- Zero protected personal characteristics are generated or used.
"""

from datetime import datetime, timedelta, timezone
import hashlib
from typing import Any

import numpy as np
import pandas as pd


def _doc_hash(seed_text: str) -> str:
    return "sha256_" + hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:24]


def _cohort_split(cohort_idx: int, n_cohorts: int) -> int:
    """Partition cohorts deterministically 60% Train (0), 20% Val (1), 20% Test (2)."""
    tr_cut = max(1, int(round(n_cohorts * 0.60)))
    va_cut = max(tr_cut + 1, int(round(n_cohorts * 0.80)))
    if cohort_idx < tr_cut:
        return 0
    if cohort_idx < va_cut:
        return 1
    return 2


def _day_window_for_split(sp: int) -> tuple[float, float]:
    if sp == 0:
        return (0.2, 35.8)
    if sp == 1:
        return (36.2, 47.8)
    return (48.2, 59.8)


def generate_banking_dataset(n_transactions: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered banking/UPI transactions across independent cohorts."""
    rng = np.random.default_rng(seed)
    start_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    # 30 cohorts -> 18 train, 6 val, 6 test (adaptive if tiny n_transactions)
    n_cohorts = 15 if n_transactions < 600 else 30
    tx_types = ["UPI_P2P", "UPI_P2M", "IMPS", "NEFT", "RTGS", "CARD_ECOM", "WALLET_TRANSFER"]
    tx_type_probs = [0.40, 0.24, 0.14, 0.10, 0.04, 0.05, 0.03]
    channels = ["MOBILE_APP", "WEB_PORTAL", "API_GATEWAY", "POS_TERMINAL", "UPI_HANDLE"]

    # Cohort roles: ~40% pure legit, ~40% mixed legit+fraud, ~20% dedicated fraud rings (balanced inside each split)
    cohort_specs: list[dict[str, Any]] = []
    for c in range(n_cohorts):
        sp = _cohort_split(c, n_cohorts)
        d_lo, d_hi = _day_window_for_split(sp)
        # Ensure every split gets mixed, pure-legit, and fraud-focused cohorts
        role_mod = c % 5
        role = "pure_legit" if role_mod in (0, 2) else ("mixed" if role_mod in (1, 3) else "fraud_ring")

        n_accts = 18 if role != "fraud_ring" else 14
        accts = [f"acct_c{c:02d}_{i:03d}" for i in range(n_accts)]
        # Household & corporate devices/IPs shared within bounded clusters inside cohort c
        devs = [f"dev_c{c:02d}_{i:02d}" for i in range(max(4, n_accts // 2))]
        ips = [f"ip_c{c:02d}_{i:02d}" for i in range(max(4, n_accts // 3))]
        merchants = [f"merch_c{c:02d}_{i:02d}" for i in range(4)]

        # Local merchant hubs & peer groups strictly inside cohort c
        local_merch_hubs = accts[:2]
        acct_dev = {a: devs[i % len(devs)] for i, a in enumerate(accts)}
        acct_ip = {a: ips[i % len(ips)] for i, a in enumerate(accts)}
        acct_peers = {
            a: [accts[(i + k) % len(accts)] for k in range(1, min(5, len(accts)))]
            for i, a in enumerate(accts)
        }
        cohort_specs.append(
            {
                "cid": c,
                "sp": sp,
                "d_lo": d_lo,
                "d_hi": d_hi,
                "role": role,
                "accts": accts,
                "devs": devs,
                "ips": ips,
                "merchants": merchants,
                "local_merch_hubs": local_merch_hubs,
                "acct_dev": acct_dev,
                "acct_ip": acct_ip,
                "acct_peers": acct_peers,
                "mules": [f"acct_mule_c{c:02d}_{i:02d}" for i in range(3)],
                "aggs": [f"acct_agg_c{c:02d}_{i:02d}" for i in range(2)],
                "dorms": [f"acct_dorm_c{c:02d}_{i:02d}" for i in range(3)],
                "ring_devs": [f"dev_ring_c{c:02d}_{i:02d}" for i in range(2)],
                "ring_ips": [f"ip_ring_c{c:02d}_{i:02d}" for i in range(2)],
                "f_senders": [f"acct_fsrc_c{c:02d}_{i:02d}" for i in range(8)],
            }
        )

    legit_cohorts = [cs for cs in cohort_specs if cs["role"] in ("pure_legit", "mixed")]
    fraud_cohorts = [cs for cs in cohort_specs if cs["role"] in ("mixed", "fraud_ring")]

    rows: list[dict[str, Any]] = []
    tx_counter = 1
    n_legit = int(n_transactions * 0.84)

    # 1. Generate realistic legitimate transactions across cohorts (with legitimate hubs, high-value, velocity & sharing)
    for _ in range(n_legit):
        cs = legit_cohorts[int(rng.integers(0, len(legit_cohorts)))]
        d_off = float(rng.uniform(cs["d_lo"], cs["d_hi"]))
        hour = int(rng.choice([8, 9, 10, 12, 14, 16, 18, 20, 22, 23, 1], p=[0.11, 0.12, 0.12, 0.12, 0.12, 0.11, 0.10, 0.08, 0.05, 0.04, 0.03]))
        ts = start_dt + timedelta(days=int(d_off), hours=hour, minutes=int(rng.integers(0, 60)))

        accts = cs["accts"]
        sender = accts[int(rng.integers(0, len(accts)))]
        # 20% legitimate fan-in payments to cohort merchant/payroll hubs, 65% recurring peers, 15% new cohort counterparty
        r_pick = rng.random()
        if r_pick < 0.20:
            receiver = cs["local_merch_hubs"][int(rng.integers(0, len(cs["local_merch_hubs"])))]
            if receiver == sender:
                receiver = accts[(accts.index(sender) + 1) % len(accts)]
            ben_age = int(rng.integers(10, 400)) if rng.random() < 0.70 else int(rng.integers(0, 8))
        elif r_pick < 0.85:
            receiver = str(rng.choice(cs["acct_peers"][sender]))
            ben_age = int(rng.integers(15, 720))
        else:
            receiver = accts[int(rng.integers(0, len(accts)))]
            if receiver == sender:
                receiver = accts[(accts.index(sender) + 2) % len(accts)]
            ben_age = int(rng.integers(0, 10))

        ttype = str(rng.choice(tx_types, p=tx_type_probs))
        # Overlapping realistic amounts (~10% legitimate high-value business/NEFT/RTGS)
        if rng.random() < 0.08:
            amount = float(np.round(rng.uniform(50000.0, 260000.0), 2))
            channel = "WEB_PORTAL" if ttype in ("RTGS", "NEFT") else "MOBILE_APP"
        elif ttype in ("RTGS", "NEFT"):
            amount = float(np.round(np.clip(np.exp(rng.normal(10.0, 0.95)), 500.0, 350000.0), 2))
            channel = "WEB_PORTAL"
        elif ttype in ("UPI_P2P", "UPI_P2M"):
            if rng.random() < 0.22:
                amount = float(np.round(np.clip(np.exp(rng.normal(9.5, 0.85)), 1500.0, 180000.0), 2))
            else:
                amount = float(np.round(np.clip(np.exp(rng.normal(7.5, 1.05)), 50.0, 95000.0), 2))
            channel = "UPI_HANDLE" if ttype == "UPI_P2P" else "MOBILE_APP"
        else:
            amount = float(np.round(np.clip(np.exp(rng.normal(8.6, 0.95)), 100.0, 220000.0), 2))
            channel = str(rng.choice(channels[:4]))

        # Bounded shared household/corporate device & IP reuse inside cohort ONLY
        dev = cs["acct_dev"][sender] if rng.random() < 0.90 else cs["devs"][int(rng.integers(0, len(cs["devs"])))]
        ip = cs["acct_ip"][sender] if rng.random() < 0.88 else cs["ips"][int(rng.integers(0, len(cs["ips"])))]
        merch = str(rng.choice(cs["merchants"])) if ttype in ("UPI_P2M", "CARD_ECOM") else None

        rows.append(
            {
                "transaction_id": f"tx_{tx_counter:07d}",
                "timestamp": ts,
                "sender_account_token": sender,
                "receiver_account_token": receiver,
                "amount": amount,
                "currency": "INR",
                "transaction_type": ttype,
                "payment_channel": channel,
                "merchant_token": merch,
                "device_token": dev,
                "ip_token": ip,
                "beneficiary_age": ben_age,
                "transaction_status": "COMPLETED" if rng.random() < 0.97 else "FAILED",
                "is_fraud_label": 0,
                "fraud_pattern": "legitimate",
            }
        )
        tx_counter += 1

    # 2. Generate ~16% fraud rows inside mixed & fraud_ring cohorts (overlapping amounts, aged beneficiaries, low-val probing)
    while len(rows) < n_transactions:
        cs = fraud_cohorts[int(rng.integers(0, len(fraud_cohorts)))]
        d_off = float(rng.uniform(cs["d_lo"], cs["d_hi"]))
        base_hour = int(rng.choice([0, 1, 2, 3, 9, 11, 14, 17, 21, 23]))
        base_ts = start_dt + timedelta(days=int(d_off), hours=base_hour, minutes=int(rng.integers(0, 55)))

        mules = cs["mules"]
        aggs = cs["aggs"]
        dorms = cs["dorms"]
        # In mixed cohorts, 35% of fraud touches cohort members/devices naturally creating mixed legit+fraud components
        if cs["role"] == "mixed" and rng.random() < 0.35:
            r_devs = cs["devs"]
            r_ips = cs["ips"]
            f_senders = cs["accts"][2:8]
        else:
            r_devs = cs["ring_devs"]
            r_ips = cs["ring_ips"]
            f_senders = cs["f_senders"]

        pattern = str(
            rng.choice(
                [
                    "velocity_burst",
                    "money_mule_fan_in_out",
                    "circular_layering",
                    "dormant_reactivation",
                    "shared_device_ring",
                ],
                p=[0.26, 0.28, 0.16, 0.14, 0.16],
            )
        )

        # Realistic amount & age overlap (25% stealth low-value probing Rs 800-12k; 38% aged beneficiaries)
        stealth_ben_age = int(rng.integers(10, 220)) if rng.random() < 0.38 else int(rng.integers(0, 7))

        if pattern == "velocity_burst" and len(rows) + 4 <= n_transactions:
            sender = f_senders[int(rng.integers(0, len(f_senders)))]
            dev = r_devs[int(rng.integers(0, len(r_devs)))]
            ip = r_ips[int(rng.integers(0, len(r_ips)))]
            burst_len = int(rng.integers(3, 6))
            for step in range(burst_len):
                if len(rows) >= n_transactions:
                    break
                ts = base_ts + timedelta(minutes=step * int(rng.integers(2, 12)))
                receiver = mules[int(rng.integers(0, len(mules)))]
                amt = float(np.round(rng.uniform(1200, 11000) if rng.random() < 0.25 else rng.uniform(14000, 95000), 2))
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": ts,
                        "sender_account_token": sender,
                        "receiver_account_token": receiver,
                        "amount": amt,
                        "currency": "INR",
                        "transaction_type": str(rng.choice(["UPI_P2P", "IMPS"])),
                        "payment_channel": "MOBILE_APP",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": stealth_ben_age,
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "velocity_burst",
                    }
                )
                tx_counter += 1

        elif pattern == "money_mule_fan_in_out" and len(rows) + 4 <= n_transactions:
            mule = mules[int(rng.integers(0, len(mules)))]
            aggregator = aggs[int(rng.integers(0, len(aggs)))]
            dev = r_devs[int(rng.integers(0, len(r_devs)))]
            ip = r_ips[int(rng.integers(0, len(r_ips)))]
            total_in = 0.0
            for step in range(3):
                if len(rows) >= n_transactions - 1:
                    break
                victim = f_senders[int(rng.integers(0, len(f_senders)))]
                amt = float(np.round(rng.uniform(2500, 12000) if rng.random() < 0.20 else rng.uniform(14000, 65000), 2))
                total_in += amt
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": base_ts + timedelta(minutes=step * 4),
                        "sender_account_token": victim,
                        "receiver_account_token": mule,
                        "amount": amt,
                        "currency": "INR",
                        "transaction_type": "UPI_P2P",
                        "payment_channel": "UPI_HANDLE",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": stealth_ben_age,
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "money_mule_fan_in_out",
                    }
                )
                tx_counter += 1
            if len(rows) < n_transactions:
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": base_ts + timedelta(minutes=15),
                        "sender_account_token": mule,
                        "receiver_account_token": aggregator,
                        "amount": float(np.round(total_in * rng.uniform(0.82, 0.96), 2)),
                        "currency": "INR",
                        "transaction_type": "IMPS",
                        "payment_channel": "API_GATEWAY",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": stealth_ben_age,
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "money_mule_fan_in_out",
                    }
                )
                tx_counter += 1

        elif pattern == "circular_layering" and len(rows) + 3 <= n_transactions:
            cycle_nodes = list(rng.choice(mules, size=min(3, len(mules)), replace=False))
            dev = r_devs[int(rng.integers(0, len(r_devs)))]
            ip = r_ips[int(rng.integers(0, len(r_ips)))]
            amt = float(np.round(rng.uniform(22000, 145000), 2))
            for i in range(len(cycle_nodes)):
                if len(rows) >= n_transactions:
                    break
                s = str(cycle_nodes[i])
                r = str(cycle_nodes[(i + 1) % len(cycle_nodes)])
                rows.append(
                    {
                        "transaction_id": f"tx_{tx_counter:07d}",
                        "timestamp": base_ts + timedelta(minutes=i * 6),
                        "sender_account_token": s,
                        "receiver_account_token": r,
                        "amount": float(np.round(amt * (0.96 ** i), 2)),
                        "currency": "INR",
                        "transaction_type": "IMPS",
                        "payment_channel": "WEB_PORTAL",
                        "merchant_token": None,
                        "device_token": dev,
                        "ip_token": ip,
                        "beneficiary_age": stealth_ben_age,
                        "transaction_status": "COMPLETED",
                        "is_fraud_label": 1,
                        "fraud_pattern": "circular_layering",
                    }
                )
                tx_counter += 1

        elif pattern == "dormant_reactivation":
            sender = dorms[int(rng.integers(0, len(dorms)))]
            receiver = mules[int(rng.integers(0, len(mules)))]
            rows.append(
                {
                    "transaction_id": f"tx_{tx_counter:07d}",
                    "timestamp": base_ts,
                    "sender_account_token": sender,
                    "receiver_account_token": receiver,
                    "amount": float(np.round(rng.uniform(28000, 185000), 2)),
                    "currency": "INR",
                    "transaction_type": "NEFT",
                    "payment_channel": "WEB_PORTAL",
                    "merchant_token": None,
                    "device_token": r_devs[int(rng.integers(0, len(r_devs)))],
                    "ip_token": r_ips[int(rng.integers(0, len(r_ips)))],
                    "beneficiary_age": int(rng.integers(0, 4)),
                    "transaction_status": "COMPLETED",
                    "is_fraud_label": 1,
                    "fraud_pattern": "dormant_reactivation",
                }
            )
            tx_counter += 1

        else:  # shared_device_ring
            dev = r_devs[int(rng.integers(0, len(r_devs)))]
            ip = r_ips[int(rng.integers(0, len(r_ips)))]
            sender = f_senders[int(rng.integers(0, len(f_senders)))]
            receiver = mules[int(rng.integers(0, len(mules)))]
            rows.append(
                {
                    "transaction_id": f"tx_{tx_counter:07d}",
                    "timestamp": base_ts,
                    "sender_account_token": sender,
                    "receiver_account_token": receiver,
                    "amount": float(np.round(rng.uniform(1000, 9500) if rng.random() < 0.25 else rng.uniform(12000, 88000), 2)),
                    "currency": "INR",
                    "transaction_type": "UPI_P2P",
                    "payment_channel": "MOBILE_APP",
                    "merchant_token": None,
                    "device_token": dev,
                    "ip_token": ip,
                    "beneficiary_age": stealth_ben_age,
                    "transaction_status": "COMPLETED",
                    "is_fraud_label": 1,
                    "fraud_pattern": "shared_device_ring",
                }
            )
            tx_counter += 1

    df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
    df["transaction_id"] = [f"tx_{i+1:07d}" for i in range(len(df))]
    return df


def generate_insurance_claims_dataset(n_claims: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered insurance claims across independent regional provider cohorts."""
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    n_cohorts = 15 if n_claims < 600 else 25
    claim_types = [
        "HEALTH_HOSPITALIZATION",
        "MOTOR_ACCIDENT",
        "MOTOR_THEFT",
        "LIFE_TERM",
        "PROPERTY_FIRE",
    ]
    type_baselines = {
        "HEALTH_HOSPITALIZATION": 85000.0,
        "MOTOR_ACCIDENT": 42000.0,
        "MOTOR_THEFT": 195000.0,
        "LIFE_TERM": 450000.0,
        "PROPERTY_FIRE": 260000.0,
    }

    cohorts: list[dict[str, Any]] = []
    for c in range(n_cohorts):
        sp = _cohort_split(c, n_cohorts)
        d_lo, d_hi = _day_window_for_split(sp)
        role_mod = c % 5
        role = "pure_legit" if role_mod in (0, 2) else ("mixed" if role_mod in (1, 3) else "fraud_ring")
        n_cust = 32
        cohorts.append({
            "cid": c,
            "sp": sp,
            "d_lo": d_lo,
            "d_hi": d_hi,
            "role": role,
            "claimants": [f"clm_cust_c{c:02d}_{i:03d}" for i in range(n_cust)],
            "policies": [f"pol_c{c:02d}_{i:03d}" for i in range(n_cust)],
            "providers": [f"prov_c{c:02d}_{i:02d}" for i in range(4)],
            "agents": [f"agt_c{c:02d}_{i:02d}" for i in range(3)],
            "pay_accts": [f"pay_c{c:02d}_{i:03d}" for i in range(n_cust)],
            "c_provs": [f"prov_coll_c{c:02d}_{i:02d}" for i in range(2)],
            "c_agts": [f"agt_coll_c{c:02d}_{i:02d}" for i in range(2)],
            "c_pays": [f"pay_ring_c{c:02d}_{i:02d}" for i in range(2)],
            "c_custs": [f"clm_fcust_c{c:02d}_{i:02d}" for i in range(10)],
            "c_hashes": [_doc_hash(f"reused_inv_c{c:02d}_{i}") for i in range(3)],
        })

    legit_cohorts = [co for co in cohorts if co["role"] in ("pure_legit", "mixed")]
    fraud_cohorts = [co for co in cohorts if co["role"] in ("mixed", "fraud_ring")]

    rows: list[dict[str, Any]] = []
    claim_counter = 1
    n_legit = int(n_claims * 0.82)

    for _ in range(n_legit):
        co = legit_cohorts[int(rng.integers(0, len(legit_cohorts)))]
        d_off = float(rng.uniform(co["d_lo"], co["d_hi"]))
        sub_dt = base_dt + timedelta(days=d_off)
        policy_age_days = int(rng.integers(5, 32)) if rng.random() < 0.08 else int(rng.integers(45, 900))
        pol_start = sub_dt - timedelta(days=policy_age_days)
        inc_delay = int(rng.integers(1, 14))
        inc_dt = max(pol_start + timedelta(days=2), sub_dt - timedelta(days=inc_delay))

        idx = int(rng.integers(0, len(co["claimants"])))
        ctype = str(rng.choice(claim_types, p=[0.44, 0.32, 0.08, 0.08, 0.08]))
        mult = rng.uniform(1.8, 3.2) if rng.random() < 0.08 else rng.lognormal(0.0, 0.38)
        amt = float(np.round(type_baselines[ctype] * mult, 2))
        doc_h = [_doc_hash(f"legit_doc_{claim_counter}_{k}") for k in range(int(rng.integers(1, 3)))]
        # Realistic family shared payout account inside cohort (5%)
        pay_pick = co["pay_accts"][idx % 10] if rng.random() < 0.05 else co["pay_accts"][idx]

        rows.append(
            {
                "claim_id": f"clm_{claim_counter:07d}",
                "policy_token": co["policies"][idx],
                "claimant_token": co["claimants"][idx],
                "provider_token": co["providers"][int(rng.integers(0, len(co["providers"])))],
                "agent_token": co["agents"][int(rng.integers(0, len(co["agents"])))],
                "claim_type": ctype,
                "claim_amount": amt,
                "policy_start_date": pol_start,
                "incident_date": inc_dt,
                "submission_date": sub_dt,
                "payment_account_token": pay_pick,
                "supporting_document_hashes": doc_h,
                "claim_status": "SUBMITTED",
                "is_fraud_label": 0,
                "is_duplicate_label": 0,
                "fraud_pattern": "legitimate",
            }
        )
        claim_counter += 1

    while len(rows) < n_claims:
        co = fraud_cohorts[int(rng.integers(0, len(fraud_cohorts)))]
        d_off = float(rng.uniform(co["d_lo"], co["d_hi"]))
        sub_dt = base_dt + timedelta(days=d_off)

        # In mixed cohorts, 30% of fraud involves local providers/agents inside the cohort (mixed legit+fraud component)
        if co["role"] == "mixed" and rng.random() < 0.30:
            c_provs = co["providers"][:2]
            c_agts = co["agents"][:2]
            c_custs = co["claimants"][:10]
        else:
            c_provs = co["c_provs"]
            c_agts = co["c_agts"]
            c_custs = co["c_custs"]

        c_pays = co["c_pays"]
        c_hashes = co["c_hashes"]

        pattern = str(
            rng.choice(
                [
                    "duplicate_doc_hash",
                    "suspiciously_early_claim",
                    "shared_payment_cluster",
                    "provider_agent_collusion",
                ],
                p=[0.28, 0.24, 0.24, 0.24],
            )
        )
        ctype = str(rng.choice(claim_types[:3], p=[0.5, 0.35, 0.15]))
        base_amt = type_baselines[ctype]
        cust = c_custs[int(rng.integers(0, len(c_custs)))]
        pol = f"pol_f_c{co['cid']:02d}_{int(rng.integers(1, 30)):03d}"

        if pattern == "duplicate_doc_hash":
            pol_start = sub_dt - timedelta(days=int(rng.integers(60, 650)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 10)))
            doc_h = [c_hashes[int(rng.integers(0, len(c_hashes)))]]
            amt = float(np.round(base_amt * rng.uniform(0.85, 2.2), 2))
            is_dup = 1
        elif pattern == "suspiciously_early_claim":
            days_since_start = int(rng.integers(1, 14))
            pol_start = sub_dt - timedelta(days=days_since_start + int(rng.integers(1, 4)))
            inc_dt = pol_start + timedelta(days=days_since_start)
            doc_h = [_doc_hash(f"early_{claim_counter}")]
            amt = float(np.round(base_amt * rng.uniform(1.8, 4.2), 2))
            is_dup = 0
        elif pattern == "shared_payment_cluster":
            pol_start = sub_dt - timedelta(days=int(rng.integers(45, 580)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 9)))
            doc_h = [_doc_hash(f"paycluster_{claim_counter}")]
            amt = float(np.round(base_amt * rng.uniform(1.2, 3.0), 2))
            is_dup = 0
        else:
            pol_start = sub_dt - timedelta(days=int(rng.integers(35, 620)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 11)))
            doc_h = [_doc_hash(f"collusion_{claim_counter}")]
            mult = rng.uniform(0.90, 1.95) if rng.random() < 0.45 else rng.uniform(2.0, 4.4)
            amt = float(np.round(base_amt * mult, 2))
            is_dup = 0

        rows.append(
            {
                "claim_id": f"clm_{claim_counter:07d}",
                "policy_token": pol,
                "claimant_token": cust,
                "provider_token": c_provs[int(rng.integers(0, len(c_provs)))],
                "agent_token": c_agts[int(rng.integers(0, len(c_agts)))],
                "claim_type": ctype,
                "claim_amount": amt,
                "policy_start_date": pol_start,
                "incident_date": inc_dt,
                "submission_date": sub_dt,
                "payment_account_token": c_pays[int(rng.integers(0, len(c_pays)))],
                "supporting_document_hashes": doc_h,
                "claim_status": "SUBMITTED",
                "is_fraud_label": 1,
                "is_duplicate_label": is_dup,
                "fraud_pattern": pattern,
            }
        )
        claim_counter += 1

    df = pd.DataFrame(rows).sort_values("submission_date").reset_index(drop=True)
    df["claim_id"] = [f"clm_{i+1:07d}" for i in range(len(df))]
    return df


def generate_lending_dataset(n_apps: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered NBFC/Lending applications across independent cohorts."""
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    n_cohorts = 15 if n_apps < 600 else 25
    loan_types = ["PERSONAL_LOAN", "MSME_WORKING_CAPITAL", "TWO_WHEELER", "CONSUMER_DURABLE", "GOLD_LOAN"]
    income_bands = ["BAND_LOW", "BAND_LOWER_MID", "BAND_MID", "BAND_UPPER_MID", "BAND_HIGH"]
    band_limit = {
        "BAND_LOW": 80000.0,
        "BAND_LOWER_MID": 180000.0,
        "BAND_MID": 350000.0,
        "BAND_UPPER_MID": 750000.0,
        "BAND_HIGH": 1500000.0,
    }

    cohorts: list[dict[str, Any]] = []
    for c in range(n_cohorts):
        sp = _cohort_split(c, n_cohorts)
        d_lo, d_hi = _day_window_for_split(sp)
        role_mod = c % 5
        role = "pure_legit" if role_mod in (0, 2) else ("mixed" if role_mod in (1, 3) else "fraud_ring")
        n_app = 60
        cohorts.append({
            "cid": c,
            "sp": sp,
            "d_lo": d_lo,
            "d_hi": d_hi,
            "role": role,
            "applicants": [f"app_cust_c{c:02d}_{i:03d}" for i in range(n_app)],
            "devices": [f"ldev_c{c:02d}_{i:03d}" for i in range(45)],
            "bank_accts": [f"lbank_c{c:02d}_{i:03d}" for i in range(52)],
            "introducers": [f"intro_c{c:02d}_{i:02d}" for i in range(3)],
            "f_apps": [f"app_fcust_c{c:02d}_{i:02d}" for i in range(12)],
            "s_devs": [f"ldev_ring_c{c:02d}_{i:02d}" for i in range(9)],
            "s_banks": [f"lbank_ring_c{c:02d}_{i:02d}" for i in range(5)],
            "r_intros": [f"intro_ring_c{c:02d}_{i:02d}" for i in range(2)],
            "r_docs": [_doc_hash(f"reused_kyc_c{c:02d}_{i}") for i in range(3)],
        })

    legit_cohorts = [co for co in cohorts if co["role"] in ("pure_legit", "mixed")]
    fraud_cohorts = [co for co in cohorts if co["role"] in ("mixed", "fraud_ring")]

    rows: list[dict[str, Any]] = []
    n_legit = int(n_apps * 0.84)

    for i in range(1, n_legit + 1):
        co = legit_cohorts[int(rng.integers(0, len(legit_cohorts)))]
        ts = base_dt + timedelta(days=float(rng.uniform(co["d_lo"], co["d_hi"])))
        idx = int(rng.integers(0, len(co["applicants"])))
        band = str(rng.choice(income_bands, p=[0.18, 0.26, 0.30, 0.18, 0.08]))
        req_mult = rng.uniform(1.05, 1.95) if rng.random() < 0.09 else rng.uniform(0.25, 1.05)
        req_amt = float(np.round(band_limit[band] * req_mult, 2))
        dev_pick = co["devices"][idx % 6] if rng.random() < 0.24 else co["devices"][idx % len(co["devices"])]
        bank_pick = co["bank_accts"][idx % 12] if rng.random() < 0.10 else co["bank_accts"][idx % len(co["bank_accts"])]
        intro_pick = co["introducers"][int(rng.integers(0, len(co["introducers"])))] if rng.random() < 0.60 else None
        rows.append(
            {
                "application_id": f"loan_{i:07d}",
                "applicant_token": co["applicants"][idx],
                "loan_type": str(rng.choice(loan_types)),
                "requested_amount": req_amt,
                "income_band": band,
                "application_timestamp": ts,
                "device_token": dev_pick,
                "bank_account_token": bank_pick,
                "introducer_token": intro_pick,
                "document_hashes": [_doc_hash(f"kyc_{i}_{k}") for k in range(int(rng.integers(1, 3)))],
                "is_anomaly_label": 0,
                "anomaly_pattern": "normal",
            }
        )

    counter = len(rows) + 1
    while len(rows) < n_apps:
        co = fraud_cohorts[int(rng.integers(0, len(fraud_cohorts)))]
        ts = base_dt + timedelta(days=float(rng.uniform(co["d_lo"], co["d_hi"])))

        if co["role"] == "mixed" and rng.random() < 0.30:
            s_devs = co["devices"][:6]
            r_intros = co["introducers"][:1]
        else:
            s_devs = co["s_devs"]
            r_intros = co["r_intros"]

        f_apps = co["f_apps"]
        s_banks = co["s_banks"]
        r_docs = co["r_docs"]

        pattern = str(
            rng.choice(
                ["repeated_application", "identity_account_mismatch", "doc_reuse", "introducer_ring"],
                p=[0.26, 0.26, 0.24, 0.24],
            )
        )
        band = str(rng.choice(income_bands[:4]))
        n_docs = int(rng.integers(1, 3))

        if pattern == "repeated_application":
            idx = int(rng.integers(0, len(f_apps)))
            dev = s_devs[idx % len(s_devs)]
            bank = s_banks[idx % len(s_banks)]
            for step in range(2):
                if len(rows) >= n_apps:
                    break
                rows.append(
                    {
                        "application_id": f"loan_{counter:07d}",
                        "applicant_token": f_apps[idx],
                        "loan_type": "PERSONAL_LOAN",
                        "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.75, 2.3), 2)),
                        "income_band": band,
                        "application_timestamp": ts + timedelta(hours=step * 3),
                        "device_token": dev,
                        "bank_account_token": bank,
                        "introducer_token": r_intros[idx % len(r_intros)],
                        "document_hashes": [_doc_hash(f"rep_{counter}_{k}") for k in range(n_docs)],
                        "is_anomaly_label": 1,
                        "anomaly_pattern": "repeated_application",
                    }
                )
                counter += 1
        elif pattern == "identity_account_mismatch":
            idx = int(rng.integers(0, len(f_apps)))
            rows.append(
                {
                    "application_id": f"loan_{counter:07d}",
                    "applicant_token": f_apps[idx],
                    "loan_type": "MSME_WORKING_CAPITAL",
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.85, 2.5), 2)),
                    "income_band": band,
                    "application_timestamp": ts,
                    "device_token": s_devs[int(rng.integers(0, len(s_devs)))],
                    "bank_account_token": s_banks[int(rng.integers(0, len(s_banks)))],
                    "introducer_token": r_intros[int(rng.integers(0, len(r_intros)))],
                    "document_hashes": [_doc_hash(f"mismatch_{counter}_{k}") for k in range(n_docs)],
                    "is_anomaly_label": 1,
                    "anomaly_pattern": "identity_account_mismatch",
                }
            )
            counter += 1
        elif pattern == "doc_reuse":
            idx = int(rng.integers(0, len(f_apps)))
            rows.append(
                {
                    "application_id": f"loan_{counter:07d}",
                    "applicant_token": f_apps[idx],
                    "loan_type": "PERSONAL_LOAN",
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.70, 2.0), 2)),
                    "income_band": band,
                    "application_timestamp": ts,
                    "device_token": s_devs[int(rng.integers(0, len(s_devs)))],
                    "bank_account_token": s_banks[idx % len(s_banks)],
                    "introducer_token": r_intros[int(rng.integers(0, len(r_intros)))],
                    "document_hashes": [r_docs[int(rng.integers(0, len(r_docs)))]]
                    + ([_doc_hash(f"extra_{counter}")] if n_docs > 1 else []),
                    "is_anomaly_label": 1,
                    "anomaly_pattern": "doc_reuse",
                }
            )
            counter += 1
        else:  # introducer_ring
            idx = int(rng.integers(0, len(f_apps)))
            rows.append(
                {
                    "application_id": f"loan_{counter:07d}",
                    "applicant_token": f_apps[idx],
                    "loan_type": "CONSUMER_DURABLE",
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.85, 2.8), 2)),
                    "income_band": band,
                    "application_timestamp": ts,
                    "device_token": s_devs[int(rng.integers(0, len(s_devs)))],
                    "bank_account_token": s_banks[int(rng.integers(0, len(s_banks)))],
                    "introducer_token": r_intros[int(rng.integers(0, len(r_intros)))],
                    "document_hashes": [r_docs[int(rng.integers(0, len(r_docs)))]]
                    + ([_doc_hash(f"extra_in_{counter}")] if n_docs > 1 else []),
                    "is_anomaly_label": 1,
                    "anomaly_pattern": "introducer_ring",
                }
            )
            counter += 1

    df = pd.DataFrame(rows).sort_values("application_timestamp").reset_index(drop=True)
    df["application_id"] = [f"loan_{i+1:07d}" for i in range(len(df))]
    return df
