"""Canonical node labels and relationship types for Neo4j and NetworkX."""

from enum import Enum


class EntityType(str, Enum):
    CUSTOMER = "Customer"
    ACCOUNT = "Account"
    TRANSACTION = "Transaction"
    DEVICE = "Device"
    IP_ADDRESS = "IPAddress"
    MERCHANT = "Merchant"
    BENEFICIARY = "Beneficiary"
    INSURANCE_POLICY = "InsurancePolicy"
    CLAIM = "Claim"
    AGENT = "Agent"
    HOSPITAL = "Hospital"
    GARAGE = "Garage"
    PROVIDER = "Provider"
    PAYMENT_ACCOUNT = "PaymentAccount"
    FINANCIAL_INSTITUTION = "FinancialInstitution"
    LOAN_APPLICATION = "LoanApplication"
    INTRODUCER = "Introducer"


class RelationType(str, Enum):
    OWNS = "OWNS"
    TRANSFERS_TO = "TRANSFERS_TO"
    USES_DEVICE = "USES_DEVICE"
    SHARES_IDENTIFIER = "SHARES_IDENTIFIER"
    SUBMITTED = "SUBMITTED"
    REFERRED_BY = "REFERRED_BY"
    SERVICED_BY = "SERVICED_BY"
    LINKED_TO = "LINKED_TO"
