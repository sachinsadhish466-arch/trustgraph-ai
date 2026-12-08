# Financial Entity Graph Schema

## Node Labels (`EntityType`)
- `Customer`, `Account`, `Transaction`, `Device`, `IPAddress`, `Merchant`, `Beneficiary`
- `InsurancePolicy`, `Claim`, `Agent`, `Provider` (`Hospital` / `Garage`), `PaymentAccount`
- `FinancialInstitution`, `LoanApplication`, `Introducer`

Every node is scoped by `(tenant_id, entity_id)` to prevent cross-tenant edge traversal.

## Relationship Types (`RelationType`)
- `(Account)-[:TRANSFERS_TO {transaction_id, amount, timestamp, channel}]->(Account|Merchant)`
- `(Account)-[:USES_DEVICE]->(Device)`
- `(Account)-[:SHARES_IDENTIFIER]->(IPAddress)`
- `(Customer)-[:OWNS]->(InsurancePolicy)`
- `(InsurancePolicy)-[:SUBMITTED]->(Claim)`
- `(Claim)-[:REFERRED_BY]->(Agent)`
- `(Claim)-[:SERVICED_BY]->(Provider)`
- `(Claim)-[:LINKED_TO]->(PaymentAccount)`
- `(Customer)-[:SUBMITTED]->(LoanApplication)`
- `(LoanApplication)-[:USES_DEVICE]->(Device)`
- `(LoanApplication)-[:LINKED_TO]->(Account)`
- `(LoanApplication)-[:REFERRED_BY]->(Introducer)`

## Traversal & Evidence Policy
Shared devices, IPs, or payout accounts are surfaced as supporting relationship indicators alongside transactional/temporal evidence—never as standalone proof of wrongdoing.
