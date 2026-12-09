# TRUSTGRAPH AI — Portfolio Screenshots Checklist

Capture these crisp `1440×900` screenshots (light or dark theme) after logging into `http://localhost:3000`:

1. **`01_login_screen.png` (`/login`)**: Shows enterprise branding, tagline, and 6 RBAC role preset buttons.
2. **`02_executive_overview.png` (`/`)**: Shows populated KPI cards, Risk Band Distribution chart, Domain Risk chart, and Priority Investigation Queue (`Synthetic Portfolio Demo` badge visible in header).
3. **`03_banking_real_time_scoring.png` (`/banking`)**: After scoring a suspicious transaction—clearly displaying Risk Score, Risk Band, SHAP feature drivers, matched rules, and generated Case ID.
4. **`04_entity_graph_explorer.png` (`/graph?entity=...`)**: Interactive 2-hop subgraph of a money-mule hub connected to sender accounts, shared devices, and IPs.
5. **`05_suspicious_networks.png` (`/networks`)**: Displays detected mule hubs, shared device clusters, circular 3-hop fund paths, and insurance payout clusters.
6. **`06_insurance_duplicate_claim.png` (`/insurance`)**: Displays claim risk score + `DUPLICATE_DOCUMENT_HASH` / `SHARED_PAYMENT_ACCOUNT` indicators + claims table.
7. **`07_lending_nbfc_risk.png` (`/lending`)**: Displays loan application scoring with introducer/device signals and protected-attribute exclusion confirmation.
8. **`08_copilot_grounded_rag.png` (`/copilot`)**: Shows LangGraph tool trace, Established Facts vs. Risk Indicators, FAISS regulatory citations (RBI / FIU-IND), and Human Approval gate.
9. **`09_model_performance.png` (`/models`)**: Shows algorithm comparison table (`rules_only` → `hybrid_graph_ml`), Gain Feature Importance bar chart, Calibration curve, and Confusion Matrix.
10. **`10_model_registry_gate.png` (`/models/registry`)**: Shows `APPROVED` v2.0.0 models alongside honestly `BLOCKED` (`REJECTED`) candidates enforcing `>85% Acc / >=80% P/R/F1`.
