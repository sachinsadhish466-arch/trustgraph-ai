# Banking & Financial Crime Use Cases

1. **UPI / IMPS Velocity Burst Detection**: Identifies rapid sequences of transfers (`tx_count_1h`, `amount_sum_1h`) above customer historical baselines to newly registered beneficiaries.
2. **Money-Mule Account Identification**: Detects high fan-in (`receiver_unique_senders`) coupled with rapid pass-through (`rapid_onward_ratio`) to aggregator accounts.
3. **Circular Transaction Layering**: Flags 2-hop and 3-hop return fund cycles (`A -> B -> C -> A`) via graph traversal.
4. **Dormant Account Reactivation**: Monitors accounts inactive for >=15 days initiating high-value NEFT/IMPS transfers from unfamiliar devices/IPs.
5. **Shared Device & IP Rings**: Surfaces clusters of distinct sender accounts operating from a single device or IP token.
6. **AML Alert Prioritization**: Combines calibrated probabilities, anomaly scores, rule severity, and graph indicators into 0–100 scores and configurable risk bands (`LOW`, `MEDIUM`, `HIGH`, `CRITICAL`) for human analyst triage.
