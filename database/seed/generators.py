"""Deterministic, realistic synthetic data generators for Banking, Insurance, and Lending.

Leakage-Hardened Design (v2):
- Fraud rings, money-mule hubs, shared devices/IPs, collusive providers/agents, payout accounts,
  and introducers are partitioned into DISJOINT pools across Train (Days 0-36),
  Validation (Days 36-48), and Test (Days 48-60) so models cannot memorize specific fraud IDs.
- All identifiers are synthetic tokenized references.
- Zero protected personal characteristics are generated or used.
"""

from datetime import datetime, timedelta, timezone
import hashlib
from typing import Any

import numpy as np
import pandas as pd


def _doc_hash(seed_text: str) -> str:
    return "sha256_" + hashlib.sha256(seed_text.encode("utf-8")).hexdigest()[:24]


def _split_index(day_offset: float) -> int:
    if day_offset < 36.0:
        return 0  # train
    if day_offset < 48.0:
        return 1  # val
    return 2      # test


def generate_banking_dataset(n_transactions: int = 5000, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered synthetic banking & UPI transactions with disjoint split fraud networks."""
    rng = np.random.default_rng(seed)
    start_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    # Disjoint customer account pools per split to avoid entity overlap on fraud bursts/mules
    legit_accounts = [f"acct_{i:04d}" for i in range(1, 601)]
    devices = [f"dev_{i:04d}" for i in range(1, 451)]
    ips = [f"ip_{i:04d}" for i in range(1, 301)]
    merchants = [f"merch_{i:04d}" for i in range(1, 121)]

    acct_device = {a: devices[i % 450] for i, a in enumerate(legit_accounts)}
    acct_ip = {a: ips[i % 300] for i, a in enumerate(legit_accounts)}
    acct_peers = {
        a: list(rng.choice(legit_accounts, size=5, replace=False))
        for a in legit_accounts
    }

    # Disjoint fraud-network pools per split (0=train, 1=val, 2=test)
    mule_pools = [
        [f"acct_mule_tr_{i:02d}" for i in range(1, 18)],
        [f"acct_mule_va_{i:02d}" for i in range(1, 10)],
        [f"acct_mule_te_{i:02d}" for i in range(1, 10)],
    ]
    agg_pools = [
        [f"acct_agg_tr_{i:02d}" for i in range(1, 6)],
        [f"acct_agg_va_{i:02d}" for i in range(1, 4)],
        [f"acct_agg_te_{i:02d}" for i in range(1, 4)],
    ]
    dormant_pools = [
        [f"acct_dorm_tr_{i:02d}" for i in range(1, 12)],
        [f"acct_dorm_va_{i:02d}" for i in range(1, 7)],
        [f"acct_dorm_te_{i:02d}" for i in range(1, 7)],
    ]
    ring_dev_pools = [
        [f"dev_ring_tr_{i:02d}" for i in range(1, 9)],
        [f"dev_ring_va_{i:02d}" for i in range(1, 6)],
        [f"dev_ring_te_{i:02d}" for i in range(1, 6)],
    ]
    ring_ip_pools = [
        [f"ip_ring_tr_{i:02d}" for i in range(1, 9)],
        [f"ip_ring_va_{i:02d}" for i in range(1, 6)],
        [f"ip_ring_te_{i:02d}" for i in range(1, 6)],
    ]
    fraud_sender_pools = [
        [f"acct_fsrc_tr_{i:03d}" for i in range(1, 140)],
        [f"acct_fsrc_va_{i:03d}" for i in range(1, 60)],
        [f"acct_fsrc_te_{i:03d}" for i in range(1, 60)],
    ]

    rows: list[dict[str, Any]] = []
    tx_counter = 1

    n_legit = int(n_transactions * 0.84)
    legit_minutes = np.sort(rng.integers(0, 60 * 24 * 60, size=n_legit))

    tx_types = ["UPI_P2P", "UPI_P2M", "IMPS", "NEFT", "RTGS", "CARD_ECOM", "WALLET_TRANSFER"]
    tx_type_probs = [0.42, 0.25, 0.14, 0.08, 0.03, 0.05, 0.03]
    channels = ["MOBILE_APP", "WEB_PORTAL", "API_GATEWAY", "POS_TERMINAL", "UPI_HANDLE"]

    for mins in legit_minutes:
        ts = start_dt + timedelta(minutes=int(mins))
        sender = legit_accounts[int(rng.integers(0, len(legit_accounts)))]
        if rng.random() < 0.82:
            receiver = str(rng.choice(acct_peers[sender]))
            if receiver == sender:
                receiver = legit_accounts[(legit_accounts.index(sender) + 1) % len(legit_accounts)]
            ben_age = int(rng.integers(15, 720))
        else:
            receiver = legit_accounts[int(rng.integers(0, len(legit_accounts)))]
            if receiver == sender:
                receiver = legit_accounts[(legit_accounts.index(sender) + 2) % len(legit_accounts)]
            ben_age = int(rng.integers(0, 12))

        ttype = str(rng.choice(tx_types, p=tx_type_probs))
        if ttype in ("RTGS", "NEFT"):
            amount = float(np.round(np.exp(rng.normal(9.4, 0.9)), 2))
            channel = "WEB_PORTAL"
        elif ttype in ("UPI_P2P", "UPI_P2M"):
            amount = float(np.round(np.exp(rng.normal(7.2, 1.05)), 2))
            channel = "UPI_HANDLE" if ttype == "UPI_P2P" else "MOBILE_APP"
        else:
            amount = float(np.round(np.exp(rng.normal(8.1, 0.95)), 2))
            channel = str(rng.choice(channels[:4]))

        amount = float(np.clip(amount, 50.0, 450000.0))
        dev = acct_device[sender] if rng.random() < 0.94 else devices[int(rng.integers(0, len(devices)))]
        ip = acct_ip[sender] if rng.random() < 0.92 else ips[int(rng.integers(0, len(ips)))]
        merch = str(rng.choice(merchants)) if ttype in ("UPI_P2M", "CARD_ECOM") else None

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

    # Generate ~16% fraud rows using STRICTLY DISJOINT entity pools per chronological split
    while len(rows) < n_transactions:
        day_offset = float(rng.uniform(0.2, 59.5))
        sp = _split_index(day_offset)
        base_hour = int(rng.choice([0, 1, 2, 3, 4, 11, 14, 19, 22, 23]))
        base_ts = start_dt + timedelta(days=int(day_offset), hours=base_hour, minutes=int(rng.integers(0, 55)))

        mules = mule_pools[sp]
        aggs = agg_pools[sp]
        dorms = dormant_pools[sp]
        r_devs = ring_dev_pools[sp]
        r_ips = ring_ip_pools[sp]
        f_senders = fraud_sender_pools[sp]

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

        if pattern == "velocity_burst" and len(rows) + 4 <= n_transactions:
            sender = f_senders[int(rng.integers(0, len(f_senders)))]
            dev = r_devs[int(rng.integers(0, len(r_devs)))]
            ip = r_ips[int(rng.integers(0, len(r_ips)))]
            burst_len = int(rng.integers(3, 6))
            for step in range(burst_len):
                if len(rows) >= n_transactions:
                    break
                ts = base_ts + timedelta(minutes=step * int(rng.integers(2, 7)))
                receiver = mules[int(rng.integers(0, len(mules)))]
                amt = float(np.round(rng.uniform(18000, 98000), 2))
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
                        "beneficiary_age": int(rng.integers(0, 4)),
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
                amt = float(np.round(rng.uniform(14000, 65000), 2))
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
                        "beneficiary_age": int(rng.integers(0, 3)),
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
                        "beneficiary_age": int(rng.integers(0, 5)),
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
            amt = float(np.round(rng.uniform(35000, 145000), 2))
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
                        "beneficiary_age": int(rng.integers(0, 6)),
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
                    "amount": float(np.round(rng.uniform(45000, 195000), 2)),
                    "currency": "INR",
                    "transaction_type": "NEFT",
                    "payment_channel": "WEB_PORTAL",
                    "merchant_token": None,
                    "device_token": r_devs[int(rng.integers(0, len(r_devs)))],
                    "ip_token": r_ips[int(rng.integers(0, len(r_ips)))],
                    "beneficiary_age": int(rng.integers(0, 2)),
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
                    "amount": float(np.round(rng.uniform(12000, 88000), 2)),
                    "currency": "INR",
                    "transaction_type": "UPI_P2P",
                    "payment_channel": "MOBILE_APP",
                    "merchant_token": None,
                    "device_token": dev,
                    "ip_token": ip,
                    "beneficiary_age": int(rng.integers(0, 5)),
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
    """Generate chronologically ordered synthetic insurance claims with disjoint split fraud clusters."""
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    policies = [f"pol_{i:04d}" for i in range(1, 901)]
    claimants = [f"clm_cust_{i:04d}" for i in range(1, 860)]
    providers = [f"prov_{i:04d}" for i in range(1, 106)]
    agents = [f"agt_{i:04d}" for i in range(1, 79)]
    pay_accts = [f"pay_{i:04d}" for i in range(1, 860)]

    # Disjoint fraud entities per split (0=train, 1=val, 2=test)
    coll_prov_pools = [
        [f"prov_coll_tr_{i:02d}" for i in range(1, 10)],
        [f"prov_coll_va_{i:02d}" for i in range(1, 6)],
        [f"prov_coll_te_{i:02d}" for i in range(1, 6)],
    ]
    coll_agt_pools = [
        [f"agt_coll_tr_{i:02d}" for i in range(1, 8)],
        [f"agt_coll_va_{i:02d}" for i in range(1, 5)],
        [f"agt_coll_te_{i:02d}" for i in range(1, 5)],
    ]
    shared_pay_pools = [
        [f"pay_ring_tr_{i:02d}" for i in range(1, 6)],
        [f"pay_ring_va_{i:02d}" for i in range(1, 4)],
        [f"pay_ring_te_{i:02d}" for i in range(1, 4)],
    ]
    fraud_cust_pools = [
        [f"clm_fcust_tr_{i:03d}" for i in range(1, 200)],
        [f"clm_fcust_va_{i:03d}" for i in range(1, 80)],
        [f"clm_fcust_te_{i:03d}" for i in range(1, 80)],
    ]
    dup_hash_pools = [
        [_doc_hash(f"reused_inv_tr_{i}") for i in range(1, 16)],
        [_doc_hash(f"reused_inv_va_{i}") for i in range(1, 8)],
        [_doc_hash(f"reused_inv_te_{i}") for i in range(1, 8)],
    ]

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

    rows: list[dict[str, Any]] = []
    claim_counter = 1
    n_legit = int(n_claims * 0.82)

    sub_days = np.sort(rng.uniform(0, 60, size=n_legit))
    for d in sub_days:
        sub_dt = base_dt + timedelta(days=float(d))
        policy_age_days = int(rng.integers(10, 900)) if rng.random() < 0.08 else int(rng.integers(45, 900))
        pol_start = sub_dt - timedelta(days=policy_age_days)
        inc_delay = int(rng.integers(1, 14))
        inc_dt = max(pol_start + timedelta(days=2), sub_dt - timedelta(days=inc_delay))

        idx = int(rng.integers(0, len(claimants)))
        ctype = str(rng.choice(claim_types, p=[0.44, 0.32, 0.08, 0.08, 0.08]))
        mult = rng.uniform(1.8, 3.0) if rng.random() < 0.07 else rng.lognormal(0.0, 0.38)
        amt = float(np.round(type_baselines[ctype] * mult, 2))
        doc_h = [_doc_hash(f"legit_doc_{claim_counter}_{k}") for k in range(int(rng.integers(1, 3)))]
        prov_pick = providers[int(rng.integers(0, len(providers)))]
        pay_pick = pay_accts[idx % 420] if rng.random() < 0.05 else pay_accts[idx]

        rows.append(
            {
                "claim_id": f"clm_{claim_counter:07d}",
                "policy_token": policies[idx % len(policies)],
                "claimant_token": claimants[idx],
                "provider_token": prov_pick,
                "agent_token": agents[int(rng.integers(0, len(agents)))],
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
        d_off = float(rng.uniform(0.5, 59.5))
        sp = _split_index(d_off)
        sub_dt = base_dt + timedelta(days=d_off)

        c_provs = coll_prov_pools[sp]
        c_agts = coll_agt_pools[sp]
        c_pays = shared_pay_pools[sp]
        c_custs = fraud_cust_pools[sp]
        c_hashes = dup_hash_pools[sp]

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
        pol = f"pol_f_{sp}_{int(rng.integers(1, 80)):03d}"

        if pattern == "duplicate_doc_hash":
            pol_start = sub_dt - timedelta(days=int(rng.integers(40, 360)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 8)))
            doc_h = [c_hashes[int(rng.integers(0, len(c_hashes)))]]
            amt = float(np.round(base_amt * rng.uniform(1.1, 2.2), 2))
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
                    "is_duplicate_label": 1,
                    "fraud_pattern": "duplicate_doc_hash",
                }
            )
        elif pattern == "suspiciously_early_claim":
            days_since_start = int(rng.integers(1, 14))
            pol_start = sub_dt - timedelta(days=days_since_start + int(rng.integers(1, 4)))
            inc_dt = pol_start + timedelta(days=days_since_start)
            amt = float(np.round(base_amt * rng.uniform(2.1, 4.2), 2))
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
                    "supporting_document_hashes": [_doc_hash(f"early_{claim_counter}")],
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 0,
                    "fraud_pattern": "suspiciously_early_claim",
                }
            )
        elif pattern == "shared_payment_cluster":
            pol_start = sub_dt - timedelta(days=int(rng.integers(25, 200)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 7)))
            amt = float(np.round(base_amt * rng.uniform(1.5, 3.0), 2))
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
                    "supporting_document_hashes": [_doc_hash(f"paycluster_{claim_counter}")],
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 0,
                    "fraud_pattern": "shared_payment_cluster",
                }
            )
        else:
            pol_start = sub_dt - timedelta(days=int(rng.integers(15, 220)))
            inc_dt = sub_dt - timedelta(days=int(rng.integers(1, 10)))
            mult = rng.uniform(1.05, 1.95) if rng.random() < 0.40 else rng.uniform(2.1, 4.4)
            amt = float(np.round(base_amt * mult, 2))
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
                    "supporting_document_hashes": [_doc_hash(f"collusion_{claim_counter}")],
                    "claim_status": "SUBMITTED",
                    "is_fraud_label": 1,
                    "is_duplicate_label": 0,
                    "fraud_pattern": "provider_agent_collusion",
                }
            )
        claim_counter += 1

    df = pd.DataFrame(rows).sort_values("submission_date").reset_index(drop=True)
    df["claim_id"] = [f"clm_{i+1:07d}" for i in range(len(df))]
    return df


def generate_lending_dataset(n_apps: int = 2400, seed: int = 42) -> pd.DataFrame:
    """Generate chronologically ordered synthetic NBFC/Lending applications with disjoint split fraud rings."""
    rng = np.random.default_rng(seed)
    base_dt = datetime(2026, 9, 1, 0, 0, tzinfo=timezone.utc)

    applicants = [f"app_cust_{i:04d}" for i in range(1, 1801)]
    devices = [f"ldev_{i:04d}" for i in range(1, 1301)]
    bank_accts = [f"lbank_{i:04d}" for i in range(1, 1601)]
    introducers = [f"intro_{i:04d}" for i in range(1, 69)]

    # Disjoint anomaly entity pools across train/val/test
    f_app_pools = [
        [f"app_fcust_tr_{i:03d}" for i in range(1, 200)],
        [f"app_fcust_va_{i:03d}" for i in range(1, 80)],
        [f"app_fcust_te_{i:03d}" for i in range(1, 80)],
    ]
    shared_dev_pools = [
        [f"ldev_ring_tr_{i:02d}" for i in range(1, 9)],
        [f"ldev_ring_va_{i:02d}" for i in range(1, 6)],
        [f"ldev_ring_te_{i:02d}" for i in range(1, 6)],
    ]
    shared_bank_pools = [
        [f"lbank_ring_tr_{i:02d}" for i in range(1, 9)],
        [f"lbank_ring_va_{i:02d}" for i in range(1, 6)],
        [f"lbank_ring_te_{i:02d}" for i in range(1, 6)],
    ]
    risky_intro_pools = [
        [f"intro_ring_tr_{i:02d}" for i in range(1, 7)],
        [f"intro_ring_va_{i:02d}" for i in range(1, 5)],
        [f"intro_ring_te_{i:02d}" for i in range(1, 5)],
    ]
    reused_doc_pools = [
        [_doc_hash(f"reused_kyc_tr_{i}") for i in range(1, 16)],
        [_doc_hash(f"reused_kyc_va_{i}") for i in range(1, 8)],
        [_doc_hash(f"reused_kyc_te_{i}") for i in range(1, 8)],
    ]

    loan_types = ["PERSONAL_LOAN", "MSME_WORKING_CAPITAL", "TWO_WHEELER", "CONSUMER_DURABLE", "GOLD_LOAN"]
    income_bands = ["BAND_LOW", "BAND_LOWER_MID", "BAND_MID", "BAND_UPPER_MID", "BAND_HIGH"]
    band_limit = {
        "BAND_LOW": 80000.0,
        "BAND_LOWER_MID": 180000.0,
        "BAND_MID": 350000.0,
        "BAND_UPPER_MID": 750000.0,
        "BAND_HIGH": 1500000.0,
    }

    rows: list[dict[str, Any]] = []
    n_legit = int(n_apps * 0.84)
    ts_days = np.sort(rng.uniform(0, 60, size=n_legit))

    for i, d in enumerate(ts_days, start=1):
        ts = base_dt + timedelta(days=float(d))
        idx = int(rng.integers(0, len(applicants)))
        band = str(rng.choice(income_bands, p=[0.18, 0.26, 0.30, 0.18, 0.08]))
        req_mult = rng.uniform(1.05, 1.85) if rng.random() < 0.08 else rng.uniform(0.25, 1.05)
        req_amt = float(np.round(band_limit[band] * req_mult, 2))
        dev_pick = devices[idx % 450] if rng.random() < 0.04 else devices[idx % len(devices)]
        intro_pick = introducers[int(rng.integers(0, len(introducers)))] if rng.random() < 0.65 else None
        rows.append(
            {
                "application_id": f"loan_{i:07d}",
                "applicant_token": applicants[idx],
                "loan_type": str(rng.choice(loan_types)),
                "requested_amount": req_amt,
                "income_band": band,
                "application_timestamp": ts,
                "device_token": dev_pick,
                "bank_account_token": bank_accts[idx % len(bank_accts)],
                "introducer_token": intro_pick,
                "document_hashes": [_doc_hash(f"kyc_{i}_{k}") for k in range(int(rng.integers(1, 3)))],
                "is_anomaly_label": 0,
                "anomaly_pattern": "normal",
            }
        )

    counter = len(rows) + 1
    while len(rows) < n_apps:
        d_off = float(rng.uniform(0.5, 59.5))
        sp = _split_index(d_off)
        ts = base_dt + timedelta(days=d_off)

        f_apps = f_app_pools[sp]
        s_devs = shared_dev_pools[sp]
        s_banks = shared_bank_pools[sp]
        r_intros = risky_intro_pools[sp]
        r_docs = reused_doc_pools[sp]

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
                        "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.85, 2.3), 2)),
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
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.9, 2.5), 2)),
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
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.75, 2.0), 2)),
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
                    "requested_amount": float(np.round(band_limit[band] * rng.uniform(0.95, 2.8), 2)),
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
