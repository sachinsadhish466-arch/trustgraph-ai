"""Parameterized Neo4j Cypher queries for entity graph ingestion and traversals."""

CONSTRAINTS_CYPHER = [
    "CREATE CONSTRAINT acct_key IF NOT EXISTS FOR (a:Account) REQUIRE (a.tenant_id, a.entity_id) IS UNIQUE",
    "CREATE CONSTRAINT dev_key IF NOT EXISTS FOR (d:Device) REQUIRE (d.tenant_id, d.entity_id) IS UNIQUE",
    "CREATE CONSTRAINT claim_key IF NOT EXISTS FOR (c:Claim) REQUIRE (c.tenant_id, c.entity_id) IS UNIQUE",
    "CREATE CONSTRAINT prov_key IF NOT EXISTS FOR (p:Provider) REQUIRE (p.tenant_id, p.entity_id) IS UNIQUE",
    "CREATE CONSTRAINT loan_key IF NOT EXISTS FOR (l:LoanApplication) REQUIRE (l.tenant_id, l.entity_id) IS UNIQUE",
]

UPSERT_BANK_TX_CYPHER = """
MERGE (s:Account {tenant_id: $tenant_id, entity_id: $sender})
MERGE (r:Account:Beneficiary {tenant_id: $tenant_id, entity_id: $receiver})
MERGE (s)-[t:TRANSFERS_TO {transaction_id: $transaction_id}]->(r)
SET t.amount = $amount,
    t.timestamp = $timestamp,
    t.channel = $payment_channel,
    t.transaction_type = $transaction_type
WITH s, r
FOREACH (_ IN CASE WHEN $device_token IS NOT NULL THEN [1] ELSE [] END |
    MERGE (d:Device {tenant_id: $tenant_id, entity_id: $device_token})
    MERGE (s)-[:USES_DEVICE]->(d)
)
FOREACH (_ IN CASE WHEN $ip_token IS NOT NULL THEN [1] ELSE [] END |
    MERGE (ip:IPAddress {tenant_id: $tenant_id, entity_id: $ip_token})
    MERGE (s)-[:SHARES_IDENTIFIER]->(ip)
)
FOREACH (_ IN CASE WHEN $merchant_token IS NOT NULL THEN [1] ELSE [] END |
    MERGE (m:Merchant {tenant_id: $tenant_id, entity_id: $merchant_token})
    MERGE (s)-[:TRANSFERS_TO {transaction_id: $transaction_id}]->(m)
)
"""

UPSERT_INSURANCE_CLAIM_CYPHER = """
MERGE (cust:Customer {tenant_id: $tenant_id, entity_id: $claimant})
MERGE (pol:InsurancePolicy {tenant_id: $tenant_id, entity_id: $policy})
MERGE (clm:Claim {tenant_id: $tenant_id, entity_id: $claim_id})
SET clm.amount = $claim_amount, clm.claim_type = $claim_type
MERGE (agt:Agent {tenant_id: $tenant_id, entity_id: $agent})
MERGE (prov:Provider {tenant_id: $tenant_id, entity_id: $provider})
MERGE (pay:PaymentAccount {tenant_id: $tenant_id, entity_id: $payment_account})
MERGE (cust)-[:OWNS]->(pol)
MERGE (pol)-[:SUBMITTED]->(clm)
MERGE (clm)-[:REFERRED_BY]->(agt)
MERGE (clm)-[:SERVICED_BY]->(prov)
MERGE (clm)-[:LINKED_TO]->(pay)
"""

ACCOUNT_NEIGHBORHOOD_CYPHER = """
MATCH path = (a:Account {tenant_id: $tenant_id, entity_id: $entity_id})-[*1..2]-(n)
RETURN path LIMIT $limit
"""
