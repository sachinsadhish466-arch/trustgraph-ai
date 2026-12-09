# Data Dictionary

All identifiers in TRUSTGRAPH AI are synthetic tokenized strings. Raw PAN, Aadhaar, or 13–19 digit card numbers are rejected by schema validation.

## 1. BankTransactionEvent (`v1.0`)
| Field | Type | Description |
|---|---|---|
| `transaction_id` | string | Unique event identifier per tenant |
| `timestamp` | datetime (UTC) | Event timestamp |
| `sender_account_token` | string | Tokenized originating account |
| `receiver_account_token` | string | Tokenized beneficiary account |
| `amount` | float (>0) | Transaction value |
| `currency` | string | ISO currency code (default `INR`) |
| `transaction_type` | enum | `UPI_P2P`, `UPI_P2M`, `IMPS`, `NEFT`, `RTGS`, `CARD_ECOM`, `WALLET_TRANSFER` |
| `payment_channel` | enum | `MOBILE_APP`, `WEB_PORTAL`, `API_GATEWAY`, `POS_TERMINAL`, `UPI_HANDLE` |
| `merchant_token` | string \| null | Tokenized merchant identifier |
| `device_token` | string \| null | Tokenized device fingerprint |
| `ip_token` | string \| null | Tokenized IP address |
| `beneficiary_age` | int (>=0) | Days since beneficiary relationship creation |
| `transaction_status` | enum | `COMPLETED`, `PENDING`, `FAILED`, `REVERSED` |

## 2. InsuranceClaimEvent (`v1.0`)
| Field | Type | Description |
|---|---|---|
| `claim_id` | string | Unique claim identifier |
| `policy_token` | string | Tokenized policy ID |
| `claimant_token` | string | Tokenized policyholder ID |
| `provider_token` | string | Tokenized hospital/garage provider |
| `agent_token` | string | Tokenized insurance agent/intermediary |
| `claim_type` | enum | `HEALTH_HOSPITALIZATION`, `MOTOR_ACCIDENT`, `MOTOR_THEFT`, `LIFE_TERM`, `PROPERTY_FIRE` |
| `claim_amount` | float (>0) | Claimed amount |
| `policy_start_date` | datetime | Policy inception date |
| `incident_date` | datetime | Incident date (`>= policy_start_date`) |
| `submission_date` | datetime | Claim filing date (`>= incident_date`) |
| `payment_account_token` | string | Tokenized payout bank account |
| `supporting_document_hashes` | list[str] | SHA-256 hashes of supporting documents |
| `claim_status` | enum | `SUBMITTED`, `UNDER_REVIEW`, `APPROVED`, `HOLD`, `CLOSED` |

## 3. LoanApplicationEvent (`v1.0`)
| Field | Type | Description |
|---|---|---|
| `application_id` | string | Unique loan application ID |
| `applicant_token` | string | Tokenized applicant identifier |
| `loan_type` | enum | `PERSONAL_LOAN`, `MSME_WORKING_CAPITAL`, `TWO_WHEELER`, `CONSUMER_DURABLE`, `GOLD_LOAN` |
| `requested_amount` | float (>0) | Requested principal amount |
| `income_band` | enum | `BAND_LOW`, `BAND_LOWER_MID`, `BAND_MID`, `BAND_UPPER_MID`, `BAND_HIGH` |
| `application_timestamp` | datetime | Submission timestamp |
| `device_token` | string | Tokenized device fingerprint |
| `bank_account_token` | string | Tokenized disbursement bank account |
| `introducer_token` | string \| null | Tokenized DSA / introducer |
| `document_hashes` | list[str] | SHA-256 hashes of KYC/income documents |

## 4. External & Research Benchmark Datasets (Local Data Store)
All external datasets live under `data/` (excluded from Git via `.gitignore`; checksums and metadata tracked in `data/manifests/datasets.json`).

### 4.1 IBM AMLSim Scenarios (`data/raw/banking/amlsim/{20K_cycle200,20K_fanin200,20K_fanin200cycle200}`)
- `nodes.csv` (`20,000` rows per scenario): `nodeid`, `isFraud` (`bool`), `init_balance` (`float`), `fraudStep` (`int`)
- `transactions.csv` (`117,805`–`120,558` rows per scenario): `sourceNodeId`, `targetNodeId`, `value`, `time`

### 4.2 GNOTHEIA Synthetic Insurance (`data/raw/insurance/gnotheia/v2/train.parquet`, 2,305 rows)
- `id`: Scenario ID
- `note`: Claim scenario taxonomy description
- `data`: Nested dict containing `claim` (`claimId`, `damagedDescription`, `dateOfLoss`, `lossSummary`), `policy`, `rules` (eligibility & consistency rule list), and `contextDocuments` (`extractedDocumentId`, `extractedDocumentContent`)

### 4.3 MobeenFatimaa Synthetic Insurance Claims (`data/raw/insurance/generated/insurance_claims_100k.parquet`, 100,000 rows x 62 cols)
- **Target**: `fraudulent` (`"Yes"` / `"No"`, ~20.0% positive)
- **Excluded Post-Decision Leakage & Protected Fields** (strictly dropped before training): `claim_status`, `approved_amount`, `payout_amount`, `fraud_risk_score`, `age`, `gender`, `marital_status`, `customer_name`, plus IDs (`claim_id`, `policy_id`, `customer_id`).

### 4.4 FreeInsuranceClaims100M Sample (`data/samples/free_insurance_100m/sample_2000.parquet`, 2,000 rows, CC-BY-NC-4.0)
- `claim_filed_date`, `incident_date`, `claim_type`, `state`, `policyholder_tenure_years`, `previous_claims_count`, `claim_amount`, `deductible`, and `is_fraud_flagged_ground_truth` (`8.25%` fraud in test slice).

### 4.5 Separated Credit Default Schema (`ml/lending/credit_risk.py`)
Strictly isolated from `lending_anomaly` application fraud:
- **Target**: `TARGET` (`1` = repayment difficulty / default)
- **Allowed Repayment Features (`CREDIT_DEFAULT_FEATURE_ALLOWLIST`)**: `amt_income_total`, `amt_credit`, `amt_annuity`, `amt_goods_price`, `credit_to_income_ratio`, `annuity_to_income_ratio`, `ext_source_1`, `ext_source_2`, `ext_source_3`, `days_employed_abs`.
