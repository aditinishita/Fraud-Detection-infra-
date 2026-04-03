# ingestion/normalizer.py
# v7 — Normalizes raw transaction events into a canonical format with PII encryption

import re
import hashlib
import uuid
import logging
from typing import Dict, Any, Optional, Tuple
from dataclasses import dataclass, asdict
from datetime import datetime

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.ingestion.schema_registry import SchemaRegistry, SchemaVersion
from fraud_ring.security.encryption import encrypt_pii, decrypt_pii  # placeholder
from fraud_ring.utils.structured_logger import StructuredLogger

logger = StructuredLogger(__name__)

# ------------------------------------------------------------------------------
# Normalized event structure
# ------------------------------------------------------------------------------

@dataclass
class NormalizedEvent:
    """Canonical representation of a transaction after normalization."""
    transaction_id: str
    user_id: str
    device_id: str
    ip_address: str
    merchant_id: str
    amount: float
    timestamp_utc: float
    currency: str
    payment_method: str
    phone: Optional[str] = None
    email_domain: Optional[str] = None
    vector_clock: Optional[str] = None
    source: str = "kafka"           # "kafka", "dlq", "replay"
    is_fraud: Optional[bool] = None
    label_confidence: Optional[float] = None

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'NormalizedEvent':
        return cls(**{
            k: v for k, v in data.items()
            if k in cls.__dataclass_fields__
        })

# ------------------------------------------------------------------------------
# Normalizer configuration
# ------------------------------------------------------------------------------

class NormalizerConfig:
    """Configuration for the normalizer."""
    def __init__(
        self,
        enable_pii_encryption: bool = True,
        encrypt_fields: Tuple[str, ...] = ("phone", "email_domain"),
        deterministic_uuids: bool = True,   # if True, generate UUIDs from raw IDs
        validate_schema: bool = True,
    ):
        self.enable_pii_encryption = enable_pii_encryption
        self.encrypt_fields = encrypt_fields
        self.deterministic_uuids = deterministic_uuids
        self.validate_schema = validate_schema

# ------------------------------------------------------------------------------
# Normalizer
# ------------------------------------------------------------------------------

class Normalizer:
    """
    Normalizes raw transaction events into a consistent format.

    Responsibilities:
        - Convert raw event fields to canonical types.
        - Generate UUIDs for entities if not already present (with optional deterministic hashing).
        - Encrypt PII fields (phone, email) before further processing.
        - Validate against schema.
        - Add metadata (source, vector clock) for downstream processing.
    """

    def __init__(
        self,
        config: Optional[NormalizerConfig] = None,
        schema_registry: Optional[SchemaRegistry] = None,
    ):
        self.config = config or NormalizerConfig()
        self.schema_registry = schema_registry or SchemaRegistry()

    def normalize(
        self,
        raw_event: Dict[str, Any],
        source: str = "kafka",
        vector_clock: Optional[str] = None,
    ) -> Optional[NormalizedEvent]:
        """
        Normalize a raw event.

        Args:
            raw_event: Raw event dictionary (may contain different field names).
            source: Source of the event (kafka, dlq, replay).
            vector_clock: Optional vector clock string (for conflict resolution).

        Returns:
            NormalizedEvent if successful, None on validation failure.
        """
        # Step 1: Extract and transform fields
        try:
            normalized = self._extract_and_transform(raw_event)
        except Exception as e:
            logger.error(f"Failed to extract/transform event: {e}")
            return None

        # Step 2: Add metadata
        normalized.source = source
        normalized.vector_clock = vector_clock

        # Step 3: Validate against schema (if enabled)
        if self.config.validate_schema:
            if not self.schema_registry.validate(normalized.to_dict()):
                logger.error(f"Schema validation failed for transaction {normalized.transaction_id}")
                return None

        # Step 4: Encrypt PII fields
        if self.config.enable_pii_encryption:
            for field in self.config.encrypt_fields:
                value = getattr(normalized, field, None)
                if value:
                    encrypted = encrypt_pii(value)
                    setattr(normalized, field, encrypted)

        return normalized

    def _extract_and_transform(self, raw: Dict[str, Any]) -> NormalizedEvent:
        """
        Extract raw fields and convert to canonical format.

        Handles variations in field names (e.g., 'txn_id' vs 'transaction_id').
        """
        # Map raw field names to canonical names
        field_mapping = {
            "transaction_id": ["transaction_id", "txn_id", "txnId"],
            "user_id": ["user_id", "userId", "uid"],
            "device_id": ["device_id", "deviceId", "device"],
            "ip_address": ["ip_address", "ip", "client_ip"],
            "merchant_id": ["merchant_id", "merchantId", "mid"],
            "amount": ["amount", "amt"],
            "timestamp_utc": ["timestamp_utc", "timestamp", "ts", "event_time"],
            "currency": ["currency", "cur"],
            "payment_method": ["payment_method", "paymentMethod", "method"],
            "phone": ["phone", "phone_number"],
            "email_domain": ["email_domain", "email", "email_domain"],
        }

        # Extract values
        extracted = {}
        for canonical, possible_names in field_mapping.items():
            value = None
            for name in possible_names:
                if name in raw:
                    value = raw[name]
                    break
            extracted[canonical] = value

        # Validate required fields
        required = ["transaction_id", "user_id", "amount", "timestamp_utc"]
        missing = [f for f in required if extracted.get(f) is None]
        if missing:
            raise ValueError(f"Missing required fields: {missing}")

        # Transform IDs to UUID if deterministic_uuids is enabled
        if self.config.deterministic_uuids:
            for field in ["transaction_id", "user_id", "device_id", "merchant_id"]:
                if extracted.get(field):
                    extracted[field] = self._to_uuid(extracted[field])

        # Ensure device_id exists; if missing, generate a deterministic one from user+ip
        if not extracted.get("device_id"):
            user_id = extracted["user_id"]
            ip = extracted.get("ip_address", "0.0.0.0")
            extracted["device_id"] = self._to_uuid(f"device:{user_id}:{ip}")

        # Ensure ip_address exists; if missing, use placeholder
        if not extracted.get("ip_address"):
            extracted["ip_address"] = "0.0.0.0"

        # Ensure merchant_id exists; if missing, generate from transaction ID?
        if not extracted.get("merchant_id"):
            extracted["merchant_id"] = self._to_uuid(f"merchant:{extracted['transaction_id']}")

        # Convert amount to float
        try:
            extracted["amount"] = float(extracted["amount"])
        except (ValueError, TypeError):
            extracted["amount"] = 0.0

        # Convert timestamp to float (Unix seconds)
        ts = extracted["timestamp_utc"]
        if isinstance(ts, (int, float)):
            extracted["timestamp_utc"] = float(ts)
        elif isinstance(ts, str):
            # Try to parse common formats
            try:
                dt = datetime.fromisoformat(ts.replace('Z', '+00:00'))
                extracted["timestamp_utc"] = dt.timestamp()
            except:
                extracted["timestamp_utc"] = 0.0
        else:
            extracted["timestamp_utc"] = 0.0

        # Set defaults for optional fields
        extracted.setdefault("currency", "USD")
        extracted.setdefault("payment_method", "credit_card")
        extracted.setdefault("phone", None)
        extracted.setdefault("email_domain", None)

        # Extract phone domain from email if email_domain missing but email present
        if not extracted.get("email_domain") and "email" in raw:
            email = raw["email"]
            if '@' in email:
                extracted["email_domain"] = email.split('@')[1].lower()

        return NormalizedEvent(**extracted)

    def _to_uuid(self, identifier: str) -> str:
        """Convert a string to a deterministic UUID (v5) using namespace DNS."""
        if self._is_uuid(identifier):
            return identifier
        # Use UUIDv5 with DNS namespace
        namespace = uuid.NAMESPACE_DNS
        return str(uuid.uuid5(namespace, identifier))

    @staticmethod
    def _is_uuid(value: str) -> bool:
        """Check if a string is a valid UUID."""
        try:
            uuid.UUID(value)
            return True
        except ValueError:
            return False

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------