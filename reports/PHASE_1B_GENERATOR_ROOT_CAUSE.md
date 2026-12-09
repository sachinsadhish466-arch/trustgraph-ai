# TRUSTGRAPH AI — Phase 1B Synthetic Generator Root Cause Analysis

## 1. Executive Summary
During Phase 1 strict joint-entity component isolation (`ml/evaluation/entity_isolation.py`), every primary synthetic benchmark collapsed into dataset-wide giant connected components, forcing all four datasets into **BLOCKED** status even though `max_cross_partition_overlap == 0` was achievable at the component boundary.

This Phase 1B audit established the exact generator-level root causes and separated genuine domain relationships from artificial global-pool glue.

## 2. Quantified Giant Connected Components (Before Phase 1B)
Measured against baseline generators (`reports/leakage_audit/phase1b_before_topology.json`):

| Dataset | Total Records | Connected Components | Isolated (Size 1) | Largest Component | % of Dataset | Mixed (Legit+Fraud) Components |
|---|---:|---:|---:|---:|---:|---:|
| **Banking** (`seed=42`) | 5,000 | 4 | 0 | 4,200 (all legit) | 84.00% | 0 |
| **Insurance** (`seed=42`) | 2,600 | 4 | 0 | 2,132 (all legit) | 82.00% | 0 |
| **Lending** (`seed=42`) | 2,600 | 158 | 122 | 1,991 (all legit) | 76.58% | 0 |
| **Hard Overlapping Banking** (`seed=101`) | 4,000 | 1 | 0 | 4,000 (3,360 legit + 640 fraud) | 100.00% | 1 |

## 3. Single-Dimension Ablation Root Cause Diagnosis
To isolate *which* shared entity pools caused global transitivity, one entity dimension at a time was removed before running `compute_joint_connected_components`:

### 3.1 Banking (`database/seed/generators.py`)
- **Ablation result**: Removing any single dimension (`sender_account_token`, `receiver_account_token`, `device_token`, `ip_token`) still left `num_comps=4, largest=4,200`.
- **Root cause**: All `4,200` legitimate records drew `sender_account_token` and `receiver_account_token` uniformly at random from a single shared global account pool, **and simultaneously** drew devices and IPs from shared global pools across those same transactions. Thus removing any 1 dimension left the remaining 3 dimensions forming a redundant Erdős–Rényi random expander over all legitimate rows.

### 3.2 Insurance (`database/seed/generators.py`)
- **Ablation result**: Removing any single dimension (`claimant_token`, `provider_token`, `agent_token`, `payment_account_token`) still left `num_comps=4, largest=2,132`.
- **Root cause**: Every legitimate claim paired random claimants from a single global claimant pool with random providers from 100 global clinics/hospitals and random agents from 80 global brokers, producing a dense 4-partite expander spanning all `2,132` legitimate claims.

### 3.3 Lending (`database/seed/generators.py`)
- **Ablation result**:
  - Baseline: `num_comps=158, largest=1,991`.
  - Without `applicant_token`: `num_comps=158, largest=1,991`.
  - Without `device_token`: `num_comps=243, largest=1,896`.
  - Without `bank_account_token`: `num_comps=170, largest=1,974`.
  - Without `introducer_token`: **`num_comps=872, largest=235`**.
- **Root cause**: Legitimate lending applicants only reused devices/bank accounts mildly, **except ~60% of applicants drew `introducer_token` from a small global pool of ~82 introducers**, gluing `1,991` records (`76.58%`) into one super-component. Removing `introducer_token` immediately shattered the legitimate population into small household/individual components (`<= 235`).

### 3.4 Hard Overlapping Banking (`ml/evaluation/generator_and_validation_audit.py`)
- **Ablation result**: `num_comps=1, largest=4,000` regardless of removing any 1 column.
- **Root cause**: Stealth fraud and legitimate transactions shared both `pers_devs` and global `ips` across the entire 4,000-row dataset, collapsing legitimate and fraudulent populations into a single indivisible 4,000-row connected component.

## 4. Secondary Integrity Defects Uncovered During Phase 1B Reconstruction
1. **Single-Feature Over-Separation in Early Draft Check**: Initial reconstruction of Lending had `s_devs` sized to only 2 devices per cohort vs. 45 legitimate devices, producing `device_degree` univariate ROC-AUC `0.9695` (`p10_p90_iou = 0.0`). This was explicitly corrected by expanding shared fraud-ring device pools (`9` devices/cohort) alongside realistic legitimate kiosk/household device sharing (`p10_p90_iou = 0.8000`, `device_degree` univariate ROC-AUC reduced to `0.5066`).
2. **Unrealistically Rare Legitimate Early Claims in Insurance**: Initial baseline had only `6` legitimate early claims `<= 30` days (`policy_to_incident_days` univariate ROC-AUC `0.8999`). Corrected to include realistic early legitimate claims (`155` legitimate claims `<= 30` days) and seasoned-policy fraud (`337` fraud claims `>= 90` days), reducing `policy_to_incident_days` univariate ROC-AUC to `0.6863` (`p10_p90_iou = 0.5996`).
3. **Lack of Legitimate High-Value / Fraudulent Low-Value Overlap in Banking**: Corrected by generating `482` (`11.48%`) legitimate high-value transactions `>= Rs 50,000`, `142` (`17.75%`) stealth low-value fraud probes `<= Rs 12,000`, `756` legitimate young-beneficiary payments `<= 7` days, and `227` aged-beneficiary fraud transfers `>= 30` days.

## 5. Remediation Design
All four generators were reconstructed around **independent regional/institutional cohorts** (`30` Banking, `25` Insurance, `25` Lending, `25` Hard Overlapping Banking):
- **Cross-Cohort Entity Isolation**: All account, device, IP, merchant, provider, agent, payment account, introducer, and document-hash namespaces are strictly cohort-scoped (`c00..c29`), eliminating accidental dataset-wide transitivity.
- **Realistic Intra-Cohort Sharing**: Households, recurring peers, local merchants, local hospitals/brokers, branch kiosks, and shared IPs still create dense multi-hop components *inside* cohorts.
- **Mixed + Pure Cohort Roles**: Within every split allocation (`60%` / `20%` / `20%`), `40%` of cohorts are `pure_legit`, `40%` are `mixed` (shared local infrastructure used by both normal customers and embedded fraud actors), and `20%` are isolated `fraud_ring` clusters.
- **Zero Forbidden Fields**: No post-decision investigation outcomes (`suspicious_documents`, `inconsistent_statements`, `identity_verified`, `approved_amount`, `payout_amount`, `fraud_risk_score`) or protected demographic attributes exist in any generated dataset.
