# TRUSTGRAPH AI — Phase 1B Entity Topology Analysis (Before vs. After)

## 1. Component Topology Comparison
Exact before-and-after measurements from `reports/leakage_audit/phase1b_before_topology.json` and `reports/leakage_audit/phase1b_diagnostics.json`:

| Dataset | Stage | Total Records | Components | Isolated (`size=1`) | Largest Component | Largest % | Mixed (`Legit+Fraud`) | Pure Legit | Pure Fraud |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **Banking** | Before | 5,000 | 4 | 0 | 4,200 | 84.00% | 0 | 1 | 3 |
| **Banking** | **After** | 5,000 | **30** | 0 | **240** | **4.80%** | **12** | **12** | **6** |
| **Insurance** | Before | 2,600 | 4 | 0 | 2,132 | 82.00% | 0 | 1 | 3 |
| **Insurance** | **After** | 2,600 | **25** | 0 | **152** | **5.85%** | **10** | **10** | **5** |
| **Lending** | Before | 2,600 | 158 | 122 | 1,991 | 76.58% | 0 | — | — |
| **Lending** | **After** | 2,600 | **92** | 46 | **145** | **5.58%** | **10** | **77** | **5** |
| **Hard Banking** | Before | 4,000 | 1 | 0 | 4,000 | 100.00% | 1 | 0 | 0 |
| **Hard Banking** | **After** | 4,000 | **25** | 0 | **230** | **5.75%** | **10** | **10** | **5** |

## 2. Reconstructed Component Size Distributions (After Phase 1B)

- **Banking**: `top_10 = [240, 238, 236, 236, 223, 222, 222, 214, 210, 209]`, median component size `184.0`, P90 component size `236.0`. Every component stays well below 5% of total records while preserving connected customer-merchant-device-IP neighborhoods.
- **Insurance**: `top_10 = [152, 142, 141, 136, 134, 133, 130, 130, 129, 127]`, median component size `119.0`, P90 component size `139.0`. Includes `10` mixed legit+fraud provider/agent subnetworks alongside `10` pure-legit and `5` collusive ring clusters.
- **Lending**: `top_10 = [145, 145, 143, 143, 136, 128, 127, 126, 125, 124]`, median component size `1.5`, P90 component size `123.9`, reflecting realistic unintroduced individual online applications (`isolated_size1 = 46`) coexisting with bounded partner/introducer networks (`10` mixed + `5` fraud rings).
- **Hard Overlapping Banking**: `top_10 = [230, 224, 221, 215, 209, 209, 206, 196, 193, 193]`, median `182.0`, P90 `218.6`. Realistic mixed local communities (`10` mixed components) eliminate artificial 100%-legit-vs-100%-fraud graph separation without forming a giant dataset component.

## 3. Entity Reuse & Multiplicity Statistics (After Phase 1B)
Verified non-trivial sharing within bounded cohorts (confirming generators do **not** fall back to trivial 1-entity-per-record assignment):

| Domain | Entity Column | Unique Entities | Mean Reuse | Median | P95 | Max Reuse |
|---|---|---:|---:|---:|---:|---:|
| Banking | `sender_account_token` | 618 | 8.09 | 8.0 | 15.0 | 22 |
| Banking | `receiver_account_token` | 519 | 9.63 | 8.0 | 24.0 | 34 |
| Banking | `device_token` | 251 | 19.92 | 20.0 | 29.0 | 40 |
| Banking | `ip_token` | 180 | 27.78 | 28.0 | 41.0 | 54 |
| Banking | `merchant_token` (`1,265` non-null) | 96 | 13.18 | 13.0 | 19.25 | 23 |
| Insurance | `claimant_token` | 762 | 3.41 | 3.0 | 6.95 | 9 |
| Insurance | `policy_token` | 904 | 2.88 | 3.0 | 6.0 | 9 |
| Insurance | `provider_token` | 110 | 23.64 | 25.0 | 35.0 | 41 |
| Insurance | `agent_token` | 90 | 28.89 | 33.5 | 44.55 | 48 |
| Insurance | `payment_account_token` | 647 | 4.02 | 3.0 | 8.70 | 27 |
| Insurance | `supporting_document_hashes` | 2,519 | 1.03 | 1.0 | 1.0 | 7 |
| Lending | `applicant_token` | 1,166 | 2.23 | 2.0 | 5.0 | 10 |
| Lending | `device_token` | 864 | 3.01 | 2.0 | 9.0 | 18 |
| Lending | `bank_account_token` | 954 | 2.73 | 2.0 | 7.0 | 14 |
| Lending | `introducer_token` (`1,731` non-null) | 90 | 19.23 | 19.0 | 32.55 | 40 |
| Lending | `document_hashes` | 2,554 | 1.02 | 1.0 | 1.0 | 6 |
| Hard Banking | `sender_account_token` | 790 | 5.06 | 5.0 | 10.0 | 15 |
| Hard Banking | `receiver_account_token` | 636 | 6.29 | 5.0 | 18.0 | 29 |
| Hard Banking | `device_token` | 595 | 6.72 | 6.0 | 15.30 | 34 |
| Hard Banking | `ip_token` | 320 | 12.50 | 12.0 | 19.0 | 28 |

## 4. Structural Integrity Assessment
Every domain now combines multi-hop intra-cohort connectivity, bounded entity hubs, and genuine `mixed` legit+fraud local overlap while guaranteeing clean disjoint component boundaries across evaluation partitions.
