# ingestion/schema_registry.py
# v7 — Schema registry for validating and versioning event schemas

import json
import logging
from typing import Dict, Any, Optional, List
from dataclasses import dataclass, field
from enum import Enum

# ------------------------------------------------------------------------------
# Optional: jsonschema for validation
# ------------------------------------------------------------------------------

try:
    import jsonschema
    from jsonschema import Draft7Validator, ValidationError
    JSONSCHEMA_AVAILABLE = True
except ImportError:
    JSONSCHEMA_AVAILABLE = False
    jsonschema = None
    ValidationError = Exception

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Schema versions
# ------------------------------------------------------------------------------

class SchemaVersion(Enum):
    """Schema version identifiers."""
    V1 = "1.0"
    V2 = "2.0"
    V3 = "3.0"
    V4 = "4.0"
    V5 = "5.0"          # current (with mode_id added to transaction features)
    LATEST = V5

# ------------------------------------------------------------------------------
# Schema definitions (JSON Schema)
# ------------------------------------------------------------------------------

# Base transaction event schema
TRANSACTION_EVENT_SCHEMA_V5 = {
    "$schema": "http://json-schema.org/draft-07/schema#",
    "type": "object",
    "required": [
        "transaction_id", "user_id", "device_id", "ip_address",
        "merchant_id", "amount", "timestamp_utc", "currency", "payment_method"
    ],
    "properties": {
        "transaction_id": {"type": "string", "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"},
        "user_id": {"type": "string", "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"},
        "device_id": {"type": "string"},
        "ip_address": {"type": "string", "format": "ipv4"},
        "merchant_id": {"type": "string", "pattern": "^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$"},
        "amount": {"type": "number", "minimum": 0},
        "timestamp_utc": {"type": "number", "minimum": 1577836800},  # 2020-01-01
        "currency": {"type": "string", "pattern": "^[A-Z]{3}$"},
        "payment_method": {"type": "string", "enum": ["credit_card", "debit_card", "paypal", "bank_transfer", "crypto"]},
        "phone": {"type": "string"},
        "email_domain": {"type": "string"},
        "vector_clock": {"type": "string"},
        # Additional fields that may appear in enriched events
        "is_fraud": {"type": "boolean"},
        "label_confidence": {"type": "number", "minimum": 0, "maximum": 1},
        "source": {"type": "string", "enum": ["kafka", "dlq", "replay"]},
    },
    "additionalProperties": True,
}

# Mapping from version to schema
SCHEMAS: Dict[SchemaVersion, Dict] = {
    SchemaVersion.V5: TRANSACTION_EVENT_SCHEMA_V5,
}

# ------------------------------------------------------------------------------
# SchemaRegistry
# ------------------------------------------------------------------------------

class SchemaRegistry:
    """
    Manages schema versions and validates incoming events.

    Features:
        - Register and retrieve schemas by version.
        - Validate events against the latest schema (or a specific version).
        - Provide version compatibility checks.
    """

    def __init__(self, default_version: SchemaVersion = SchemaVersion.LATEST):
        self.default_version = default_version
        self._validators: Dict[SchemaVersion, Any] = {}
        self._init_validators()

    def _init_validators(self):
        """Initialize JSON Schema validators for each version."""
        if not JSONSCHEMA_AVAILABLE:
            logger.warning("jsonschema not installed; validation disabled")
            return
        for version, schema in SCHEMAS.items():
            self._validators[version] = Draft7Validator(schema)

    def validate(
        self,
        event: Dict[str, Any],
        version: Optional[SchemaVersion] = None,
    ) -> bool:
        """
        Validate an event against the schema.

        Args:
            event: Event dictionary.
            version: Schema version to validate against (default: latest).

        Returns:
            True if valid, False otherwise (logs error).
        """
        if not JSONSCHEMA_AVAILABLE:
            # Validation disabled, assume valid
            return True

        version = version or self.default_version
        validator = self._validators.get(version)
        if not validator:
            logger.error(f"No validator for schema version {version}")
            return False

        try:
            validator.validate(event)
            return True
        except ValidationError as e:
            logger.error(f"Schema validation error: {e.message}")
            return False

    def get_schema(self, version: Optional[SchemaVersion] = None) -> Dict:
        """Return the schema definition for the given version."""
        version = version or self.default_version
        return SCHEMAS.get(version, {})

    def version_compatible(self, event_version: SchemaVersion, target_version: SchemaVersion) -> bool:
        """Check if an event with given version is compatible with target version."""
        # Simple backward compatibility: older events are compatible with newer schemas
        # if they don't require new required fields.
        # For simplicity, we assume V5 is backward compatible with V4, etc.
        if event_version == target_version:
            return True
        # In practice, we'd have a compatibility matrix.
        # For now, return True only if event_version <= target_version (older)
        return event_version.value <= target_version.value

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------