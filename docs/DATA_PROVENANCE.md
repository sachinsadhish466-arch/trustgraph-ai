# Data Provenance — TRUSTGRAPH AI

All raw datasets are stored immutably under `data/raw/` (excluded from Git redistribution), with machine-readable provenance, SHA-256 checksums, and schemas recorded in `data/manifests/datasets.json`.

## 1. Acquired External & Public Datasets

| Dataset ID | Source | Domain | Acquisition Method | Records |
|---|---|---|---|---|
| `amlsim_source` / `amlsim_scenarios` | `https://github.com/IBM/AMLSim` | Banking | Git clone + extracted official 20K scenarios (`20K_cycle200`, `20K_fanin200`, `20K_fanin200cycle200`) | 60,000 nodes / 356,613 transactions |
| `gnotheia_v1` | `gratex/GNOTHEIA-synthetic-insurance-dataset` | Insurance (RAG) | Hugging Face `datasets` → Parquet | 863 policy/claim contexts |
| `gnotheia_v2` | `gratex/GNOTHEIA-synthetic-insurance-dataset-v2` | Insurance (RAG) | Hugging Face `datasets` → Parquet | 2,305 policy/claim contexts |
| `insurance_generator` / `insurance_generated` | `https://github.com/MobeenFatimaa/Insurance-Claim-Fraud-Detection-Dataset-Generator` | Insurance | Git clone + executed generator (`NUM_SAMPLES=100,000`) | 100,000 claims (`20.04%` fraud) |
| `free_insurance_100m_sample` | `kalpanasubramani/FreeInsuranceClaims100M` | Insurance | Hugging Face streaming preview (2,000-row sample only) | 2,000 claims |

## 2. Kaggle / Competition-Gated Datasets (Not Downloaded Automatically)
The following datasets remain `NOT_DOWNLOADED` because `~/.kaggle/kaggle.json` credentials are not configured on this machine and competition rules require explicit user acceptance:
- `ibm_aml` (`ealtman2019/ibm-transactions-for-anti-money-laundering-aml`, CDLA-Sharing-1.0)
- `paysim` (`ealaxi/paysim1`, CC BY-SA 4.0)
- `ulb_creditcard` (`mlg-ulb/creditcardfraud`, DbCL-1.0)
- `ieee_cis` (`ieee-fraud-detection`, Kaggle non-commercial competition terms)
- `home_credit` (`home-credit-default-risk`, Kaggle non-commercial competition terms)

Once you place `~/.kaggle/kaggle.json` and accept competition rules where applicable, run:
```powershell
.\.venv\Scripts\python.exe -m scripts.download_datasets --datasets paysim ulb_creditcard
```

## 3. Internal Synthetic Datasets
- Generated deterministically via `database/seed/generators.py` using tokenized identifiers and zero protected personal attributes.
- Upgraded with **strictly disjoint entity & fraud-network holdouts** so validation and test accounts/rings do not overlap with training rings.
