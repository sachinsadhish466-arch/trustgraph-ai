# Feature Provenance & Decision-Time Availability Audit (Task 1)

Every model feature is classified as `pre_decision`, `pre_decision_conditional`, `investigation_derived`, `post_decision`, `protected`, `identifier`, `target`, or `unknown` (unknown is blocked as unsafe).

## 1. Internal Production Model Features (All Domains Verified Causal)
| Domain | Feature | Source Columns | Transformation | Calculation Time | Availability Time | Provenance | Causal Safe |
|---|---|---|---|---|---|---|---|
| `banking_internal` | `log_amount` | `amount` | log1p(amount) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `amount_vs_sender_avg` | `amount, sender_account_token, timestamp` | amount / mean(sender.amount | ts < t) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `tx_count_1h` | `sender_account_token, timestamp` | count(sender tx in [t-1h, t)) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `tx_count_24h` | `sender_account_token, timestamp` | count(sender tx in [t-24h, t)) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `amount_sum_1h` | `amount, sender_account_token, timestamp` | log1p(sum(sender.amount in [t-1h, t))) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `amount_sum_24h` | `amount, sender_account_token, timestamp` | log1p(sum(sender.amount in [t-24h, t))) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `time_since_last_tx_hours` | `sender_account_token, timestamp` | (t - max(ts < t)) / 3600s | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `is_dormant_reactivation` | `amount, sender_account_token, timestamp` | 1 if gap>=360h and amount>=25k | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `is_night_hour` | `timestamp` | 1 if hour<=4 or hour>=22 | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `beneficiary_age` | `beneficiary_age` | days since beneficiary added before tx | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `is_new_beneficiary` | `beneficiary_age` | 1 if beneficiary_age <= 5 | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `is_first_time_pair` | `sender_account_token, receiver_account_token, timestamp` | 1 if pair unseen for ts < t | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `sender_unique_receivers` | `sender_account_token, receiver_account_token, timestamp` | |{receivers}| for ts < t | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `receiver_unique_senders` | `sender_account_token, receiver_account_token, timestamp` | |{senders}| for ts < t | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `receiver_in_count_24h` | `receiver_account_token, timestamp` | count(receiver inbound in [t-24h, t)) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `rapid_onward_ratio` | `amount, sender_account_token, timestamp` | amount / inbound_to_sender_1h(< t) | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `shared_device_accounts` | `device_token, sender_account_token, timestamp` | |{accounts on device}| for ts < t | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `shared_ip_accounts` | `ip_token, sender_account_token, timestamp` | |{accounts on ip}| for ts < t | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `cycle_detected` | `sender_account_token, receiver_account_token, timestamp` | 2-3 hop return path using edges < t | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `banking_internal` | `is_upi_or_imps` | `transaction_type` | 1 if type in {UPI_P2P, IMPS, WALLET_TRANSFER} | `event.timestamp (t)` | `<= event.timestamp (strictly < t for history/graph)` | `pre_decision` | YES |
| `insurance_internal` | `log_claim_amount` | `claim_amount` | log1p(claim_amount) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `amount_vs_type_baseline` | `claim_amount, claim_type` | claim_amount / static_type_baseline | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `days_policy_to_incident` | `policy_start_date, incident_date` | (incident_date - policy_start_date) days | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `days_incident_to_submission` | `incident_date, submission_date` | (submission_date - incident_date) days | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `is_early_claim` | `policy_start_date, incident_date` | 1 if days_policy_to_incident <= 20 | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `doc_hash_reuse_count` | `supporting_document_hashes, submission_date` | prior claims sharing hash (ts < t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `claimant_prior_claims` | `claimant_token, submission_date` | prior claimant filings (ts < t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `policy_prior_claims` | `policy_token, submission_date` | prior policy filings (ts < t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `shared_payment_claimants` | `payment_account_token, claimant_token, submission_date` | |{claimants on payout acct}| (< t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `provider_claim_volume` | `provider_token, submission_date` | prior provider claims (< t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `agent_claim_volume` | `agent_token, submission_date` | prior agent claims (< t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `agent_provider_pair_count` | `agent_token, provider_token, submission_date` | prior pair claims (< t) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `insurance_internal` | `num_supporting_docs` | `supporting_document_hashes` | len(supporting_document_hashes) | `event.submission_date (t)` | `<= event.submission_date (< t for aggregates/graph)` | `pre_decision` | YES |
| `lending_internal` | `log_requested_amount` | `requested_amount` | log1p(requested_amount) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `income_band_ordinal` | `income_band` | ordinal mapping 1..5 (static) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `amount_to_income_limit_ratio` | `requested_amount, income_band` | requested_amount / band_limit | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `applicant_prior_apps_48h` | `applicant_token, application_timestamp` | count(apps in [t-48h, t)) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `applicant_total_prior_apps` | `applicant_token, application_timestamp` | count(apps < t) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `doc_hash_reuse_count` | `document_hashes, application_timestamp` | prior apps sharing KYC hash (< t) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `shared_device_applicants` | `device_token, applicant_token, application_timestamp` | |{applicants on device}| (< t) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `shared_bank_applicants` | `bank_account_token, applicant_token, application_timestamp` | |{applicants on bank}| (< t) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `introducer_volume` | `introducer_token, application_timestamp` | prior apps from introducer (< t) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `has_introducer` | `introducer_token` | 1 if introducer_token present | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `lending_internal` | `num_documents` | `document_hashes` | len(document_hashes) | `event.application_timestamp (t)` | `<= event.application_timestamp (< t for history/graph)` | `pre_decision` | YES |
| `credit_risk_repayment` | `amt_income_total` | `AMT_INCOME_TOTAL` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `amt_credit` | `AMT_CREDIT` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `amt_annuity` | `AMT_ANNUITY` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `amt_goods_price` | `AMT_GOODS_PRICE` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `credit_to_income_ratio` | `CREDIT_TO_INCOME_RATIO` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `annuity_to_income_ratio` | `ANNUITY_TO_INCOME_RATIO` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `ext_source_1` | `EXT_SOURCE_1` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `ext_source_2` | `EXT_SOURCE_2` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `ext_source_3` | `EXT_SOURCE_3` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |
| `credit_risk_repayment` | `days_employed_abs` | `DAYS_EMPLOYED_ABS` | log1p / bounded financial affordability ratio (point-in-time intake) | `application_submission_ts` | `application_submission_ts` | `pre_decision` | YES |

### Graph & Entity Aggregation Temporal Hardening
- `compute_banking_features_batch`, `compute_insurance_features_batch`, and `compute_lending_features_batch` process sorted timestamps (`row i` uses strictly `< row i`).
- `GraphIntelligenceStore.get_banking_signals`, `get_insurance_signals`, and `get_lending_signals` enforce `cutoff_ts` (`< event_ts`) via timestamped edge/event indices (`ts_epoch < cutoff_epoch`), wired directly in `backend/services/scoring_service.py` so even out-of-order replays cannot leak future graph relationships.

## 2. External Insurance 100K (`MobeenFatimaa`) Provenance Classification
| Column | Availability Timestamp | Provenance Class | Strict Intake Safe | Notes |
|---|---|---|---|---|
| `accident_severity` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `age` | `policy_origination` | `protected` | NO | Protected demographic attribute |
| `annual_income` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `approved_amount` | `claim_settlement` | `post_decision` | NO | Zeroed out deterministically on Denied fraud claims |
| `claim_amount` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `claim_duration_days` | `claim_closure_or_processing_completion` | `post_decision` | NO | Duration until claim lifecycle resolution; unavailable at initial FNOL intake |
| `claim_history_risk` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `claim_id` | `claim_intake` | `identifier` | NO | Synthetic surrogate ID |
| `claim_status` | `claim_settlement` | `post_decision` | NO | Set to Denied deterministically when fraudulent==Yes |
| `claim_submitted_at_night` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `coverage_amount` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `credit_score` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `customer_id` | `claim_intake` | `identifier` | NO | Customer surrogate ID |
| `customer_name` | `claim_intake` | `identifier` | NO | PII surrogate name |
| `deductible` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `deductible_plan` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `delayed_reporting` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `education_level` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `fraud_risk_score` | `post_investigation` | `target` | NO | Linear synthetic score used directly to derive target |
| `fraudulent` | `post_investigation` | `target` | NO | Binary target label |
| `gender` | `policy_origination` | `protected` | NO | Protected demographic attribute |
| `gps_location_match` | `intake_telematics_api_or_field_inspection` | `pre_decision_conditional` | NO | Weight +15 if No; pre-decision only when digital FNOL telemetry is automated |
| `hospital_visit` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `identity_verified` | `intake_ekyc_if_automated / manual_review_otherwise` | `pre_decision_conditional` | NO | Weight +20 if No; treated as pre-decision ONLY if automated eKYC completes prior to scoring |
| `incident_location` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `incident_type` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `inconsistent_statements` | `adjuster_interview_review` | `investigation_derived` | NO | Weight +15; statement inconsistency requires claimant/adjuster interview post-FNOL |
| `injuries` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `marital_status` | `policy_origination` | `protected` | NO | Protected demographic attribute |
| `medical_cost` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `mileage` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `multiple_claims_last_year` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `occupation` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `ownership_type` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `payment_method` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `payout_amount` | `claim_settlement` | `post_decision` | NO | Zeroed out deterministically on Denied fraud claims |
| `police_report` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `policy_active` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `policy_duration_years` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `policy_id` | `claim_intake` | `identifier` | NO | Policy surrogate ID |
| `policy_type` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `premium_amount` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `previous_claims` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `property_damage` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `rental_vehicle_cost` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `repair_cost` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `repair_shop_verified` | `intake_partner_registry_lookup` | `pre_decision_conditional` | NO | Pre-decision only via automated authorized-garage registry check |
| `suspicious_documents` | `adjuster_siu_review (un-timestamped)` | `investigation_derived` | NO | Weight +25 vs threshold 22; in source schema represents post-intake document suspicion flag without intake forensics timestamp |
| `total_loss` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `towing_cost` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `vehicle_age` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `vehicle_damage` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `vehicle_make` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `vehicle_model` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `vehicle_value` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `vehicle_year` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `weather_condition` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `witnesses` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |
| `years_with_company` | `fnol_claim_intake` | `pre_decision` | YES | Verified intake/policy/incident attribute |

### Key Decision-Time Findings
- **`claim_status`, `approved_amount`, `payout_amount`**: `post_decision` — deterministically set after fraud denial (`Approved=0`, `Payout=0`, `Status=Denied`).
- **`claim_duration_days`**: `post_decision` — only known once claim processing finishes, removed from pre-decision baseline.
- **`fraud_risk_score`**: `target` — direct generator score thresholded at `>=22` to assign `fraudulent`.
- **`suspicious_documents` & `inconsistent_statements`**: `investigation_derived` — adjuster/SIU review findings without intake timestamp (`+25` and `+15` weights).
- **`identity_verified`, `gps_location_match`, `repair_shop_verified`**: `pre_decision_conditional` — safe ONLY when backed by automated real-time eKYC / telematics / registry lookups at FNOL.
- **`age`, `gender`, `marital_status`**: `protected` — blocked from all risk predictors.

## 3. IBM AMLSim Feature Provenance
- `fraudStep` (`target` simulation step trigger attribute) and `nodeid` (`identifier`) are strictly excluded.
- Causal temporal node & topology features (`ml/training/amlsim_generalisation.py`) exclude all future-target or simulation-trigger fields.