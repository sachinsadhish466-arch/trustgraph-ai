# Automated Data Quality Report

## `synthetic_banking`
- Rows: 2000 | Columns: 15
- Pandera Validation: **PASSED**
- Missing Columns: `{'merchant_token': 1497}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 20
- Class Balance: `{'0': 0.84, '1': 0.16}`

## `synthetic_insurance`
- Rows: 1200 | Columns: 16
- Pandera Validation: **PASSED**
- Missing Columns: `{}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 12
- Class Balance: `{'0': 0.8192, '1': 0.1808}`

## `synthetic_lending`
- Rows: 1200 | Columns: 12
- Pandera Validation: **PASSED**
- Missing Columns: `{'introducer_token': 321}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 12
- Class Balance: `{'0': 0.84, '1': 0.16}`

## `gnotheia_v1`
- Rows: 863 | Columns: 3
- Pandera Validation: **PASSED**
- Missing Columns: `{}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 0
- Class Balance: `{}`

## `gnotheia_v2`
- Rows: 2305 | Columns: 3
- Pandera Validation: **PASSED**
- Missing Columns: `{}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 0
- Class Balance: `{}`

## `free_insurance_sample`
- Rows: 2000 | Columns: 13
- Pandera Validation: **PASSED**
- Missing Columns: `{'days_to_resolution': 158}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 0
- Class Balance: `{}`

## `amlsim_20k_fanin_cycle_tx`
- Rows: 50000 | Columns: 4
- Pandera Validation: **PASSED**
- Missing Columns: `{}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 0
- Class Balance: `{}`

## `amlsim_20k_fanin_cycle_nodes`
- Rows: 20000 | Columns: 4
- Pandera Validation: **PASSED**
- Missing Columns: `{}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 0
- Class Balance: `{}`

## `insurance_generated_100k`
- Rows: 100000 | Columns: 62
- Pandera Validation: **PASSED**
- Missing Columns: `{}`
- Duplicate IDs: 0 | Invalid Amounts: 0 | P99 Outliers: 0
- Class Balance: `{}`
