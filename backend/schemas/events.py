"""Versioned event schemas for Banking, Insurance, and Lending verticals."""

from datetime import datetime
import re
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


_RAW_CARD_PATTERN = re.compile(r"^\d{13,19}$")
_RAW_PAN_PATTERN = re.compile(r"^[A-Z]{5}\d{4}[A-Z]$")


def _ensure_tokenized_identifier(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    cleaned = value.strip()
    if not cleaned:
        raise ValueError(f"{field_name} cannot be blank")
    if _RAW_CARD_PATTERN.match(cleaned) or _RAW_PAN_PATTERN.match(cleaned):
        raise ValueError(
            f"{field_name} must be a tokenized synthetic identifier, not raw card/PAN credentials"
        )
    return cleaned


class BankTransactionEvent(BaseModel):
    """Versioned schema (v1.0) for Banking & Financial Crime events."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    transaction_id: str = Field(..., min_length=4, max_length=80)
    timestamp: datetime
    sender_account_token: str = Field(..., min_length=4, max_length=80)
    receiver_account_token: str = Field(..., min_length=4, max_length=80)
    amount: float = Field(..., gt=0.0, le=1_000_000_000.0)
    currency: str = Field(default="INR", min_length=3, max_length=8)
    transaction_type: Literal["UPI_P2P", "UPI_P2M", "IMPS", "NEFT", "RTGS", "CARD_ECOM", "WALLET_TRANSFER"]
    payment_channel: Literal["MOBILE_APP", "WEB_PORTAL", "API_GATEWAY", "POS_TERMINAL", "UPI_HANDLE"]
    merchant_token: str | None = Field(default=None, max_length=80)
    device_token: str | None = Field(default=None, max_length=80)
    ip_token: str | None = Field(default=None, max_length=80)
    beneficiary_age: int = Field(default=0, ge=0, le=36500)
    transaction_status: Literal["COMPLETED", "PENDING", "FAILED", "REVERSED"] = "COMPLETED"

    @field_validator(
        "sender_account_token",
        "receiver_account_token",
        "merchant_token",
        "device_token",
        "ip_token",
    )
    @classmethod
    def validate_tokens(cls, v: str | None, info) -> str | None:
        return _ensure_tokenized_identifier(v, info.field_name)

    @model_validator(mode="after")
    def check_distinct_accounts(self):
        if self.sender_account_token == self.receiver_account_token:
            raise ValueError("sender_account_token and receiver_account_token must be distinct")
        return self


class InsuranceClaimEvent(BaseModel):
    """Versioned schema (v1.0) for Insurance Claims Intelligence events."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    claim_id: str = Field(..., min_length=4, max_length=80)
    policy_token: str = Field(..., min_length=4, max_length=80)
    claimant_token: str = Field(..., min_length=4, max_length=80)
    provider_token: str = Field(..., min_length=4, max_length=80)
    agent_token: str = Field(..., min_length=4, max_length=80)
    claim_type: Literal["HEALTH_HOSPITALIZATION", "MOTOR_ACCIDENT", "MOTOR_THEFT", "LIFE_TERM", "PROPERTY_FIRE"]
    claim_amount: float = Field(..., gt=0.0, le=500_000_000.0)
    policy_start_date: datetime
    incident_date: datetime
    submission_date: datetime
    payment_account_token: str = Field(..., min_length=4, max_length=80)
    supporting_document_hashes: list[str] = Field(default_factory=list, max_length=25)
    claim_status: Literal["SUBMITTED", "UNDER_REVIEW", "APPROVED", "HOLD", "CLOSED"] = "SUBMITTED"

    @field_validator(
        "policy_token",
        "claimant_token",
        "provider_token",
        "agent_token",
        "payment_account_token",
    )
    @classmethod
    def validate_tokens(cls, v: str, info) -> str:
        res = _ensure_tokenized_identifier(v, info.field_name)
        assert res is not None
        return res

    @model_validator(mode="after")
    def validate_dates(self):
        if self.submission_date < self.incident_date:
            raise ValueError("submission_date cannot precede incident_date")
        if self.incident_date < self.policy_start_date:
            raise ValueError("incident_date cannot precede policy_start_date")
        return self


class LoanApplicationEvent(BaseModel):
    """Versioned schema (v1.0) for Lending & NBFC Risk Intelligence events."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0"] = "1.0"
    application_id: str = Field(..., min_length=4, max_length=80)
    applicant_token: str = Field(..., min_length=4, max_length=80)
    loan_type: Literal["PERSONAL_LOAN", "MSME_WORKING_CAPITAL", "TWO_WHEELER", "CONSUMER_DURABLE", "GOLD_LOAN"]
    requested_amount: float = Field(..., gt=0.0, le=100_000_000.0)
    income_band: Literal["BAND_LOW", "BAND_LOWER_MID", "BAND_MID", "BAND_UPPER_MID", "BAND_HIGH"]
    application_timestamp: datetime
    device_token: str = Field(..., min_length=4, max_length=80)
    bank_account_token: str = Field(..., min_length=4, max_length=80)
    introducer_token: str | None = Field(default=None, max_length=80)
    document_hashes: list[str] = Field(default_factory=list, max_length=20)

    @field_validator(
        "applicant_token",
        "device_token",
        "bank_account_token",
        "introducer_token",
    )
    @classmethod
    def validate_tokens(cls, v: str | None, info) -> str | None:
        return _ensure_tokenized_identifier(v, info.field_name)
