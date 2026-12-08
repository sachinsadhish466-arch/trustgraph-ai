# Insurance Claims Intelligence Use Cases

1. **Document Hash Duplicate Detection**: Compares SHA-256 `supporting_document_hashes` across historical claims to catch recycled medical invoices or repair bills.
2. **Suspiciously Early Claims**: Evaluates `days_policy_to_incident` to surface high-value claims occurring shortly after policy inception.
3. **Shared Payment Account Clusters**: Traverses `Claim -> LINKED_TO -> PaymentAccount` to detect payouts routed to accounts shared across unrelated claimants.
4. **Hospital, Garage & Agent Collusion**: Monitors `(agent_token, provider_token)` co-occurrence frequency and provider-level claim amount inflation relative to claim-type baselines.
5. **SIU Escalation Workflow**: Presents risk indicators and SHAP drivers to authorized SIU investigators; never auto-rejects claims.
