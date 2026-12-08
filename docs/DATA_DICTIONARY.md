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
