# TRUSTGRAPH AI — Live Demo Walkthrough Guide (5 Minutes)

> **Environment Note:** Runs strictly on synthetic demonstration data. Use the one-click role presets on `/login` (`http://localhost:3000/login`).

## Step 1 — Sign In & Role-Based Executive Overview (`/login` → `/`)
1. Open `/login` and click **Senior Investigator** (`investigator@trustgraph.ai`), then **Sign in to Workspace**.
2. Observe the live KPI cards (`/overview`), Risk Band Distribution, Vertical Average Risk Scores, and Priority Investigation Queue (`CRITICAL`/`HIGH` alerts generated during seeding).

## Step 2 — Real-Time Banking Fraud & Dormant Reactivation Scoring (`/banking`)
1. Navigate to **Banking Risk** (`/banking`), keep or customize the pre-filled cohort transaction (`acct_c00_0001` → `acct_mule_c02_00`, `Rs 72,000`, `beneficiary_age = 1`), and click **Score Transaction**.
2. Inspect the live response: Risk Score (`0–100`), Risk Band, calibrated ML probability, Isolation Forest anomaly score, matched rules, SHAP top contributing features, and auto-created Case ID.

## Step 3 — Graph Network Exploration & Node2Vec Peer Similarity (`/networks` → `/graph`)
1. Open **Suspicious Networks** (`/networks`) to see live fan-in mule hubs, shared device clusters, 3-hop circular fund flows, and insurance shared payment clusters.
2. Click **Inspect** on any mule hub to deep-link into `/graph?entity=...` and traverse 1–3 hop interactive neighborhoods, or click **Profile** to view `/banking/accounts?account=...` (showing Node2Vec cosine-similar peers).

## Step 4 — Insurance Claims & Lending NBFC Modules (`/insurance`, `/lending`)
1. Score a claim on **Insurance Claims** (`/insurance`) using duplicate document hashes / early policy start dates and observe `DUPLICATE_DOCUMENT_HASH` / `SUSPICIOUSLY_EARLY_CLAIM` explanations requiring SIU human review.
2. Score a loan application on **Lending & NBFC Risk** (`/lending`) and verify zero protected demographic features enter scoring.

## Step 5 — Case Workbench & LangGraph RAG Copilot (`/cases`, `/copilot`)
1. Open **AML Investigation** (`/cases`), select an `OPEN` case, review linked evidence, and run **Ask Copilot** (or open `/copilot` directly).
2. Inspect the grounded brief separating **Established Facts**, **Risk Indicators**, **Policy Citations (RBI/IRDAI/FIU-IND)**, and the **Mandatory Human Approval Gate**. Note investigators can record formal dispositions with rationale, written to `/audit-logs`.

## Step 6 — MLOps Governance, Promotion Blocking & Drift (`/models`, `/models/registry`, `/data-quality`)
1. Open **Model Performance** (`/models`) to switch across the 7 registered models (`banking_fraud v2.0.0`, `dormant_reactivation v2.0.0`, `insurance_fraud v2.0.0`, `lending_anomaly v2.0.0`, `hard_banking_fraud v2.0.0`, `money_mule v2.0.0`, `duplicate_claims v2.0.0`) and inspect confusion matrices, calibration curves, and gain importance.
2. Open **Model Registry** (`/models/registry`) — sign in as **Risk Manager** (`riskmanager@trustgraph.ai`) and try promoting a **BLOCKED (`REJECTED`)** model to see the HTTP 400 promotion gate reject it while passing models support governed promotion/rollback.
