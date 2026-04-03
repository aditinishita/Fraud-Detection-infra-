# utils/validation.py
# v7 — Validation utilities for the fraud ring detection system

import re
from datetime import datetime
from typing import Any, Dict, List, Optional, Union

import numpy as np

# ------------------------------------------------------------------------------
# Custom exception for validation errors
# ------------------------------------------------------------------------------

class ValidationError(Exception):
    """Raised when a validation check fails."""
    pass

# ------------------------------------------------------------------------------
# UUID validation (standard format)
# ------------------------------------------------------------------------------

UUID_PATTERN = re.compile(
    r'^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$',
    re.IGNORECASE
)

def validate_uuid(uuid_str: str) -> bool:
    """
    Validate that a string matches the UUID format (version 4).
    Returns True if valid, False otherwise.
    """
    return bool(UUID_PATTERN.match(uuid_str))

# ------------------------------------------------------------------------------
# Timestamp validation
# ------------------------------------------------------------------------------

def validate_timestamp(
    ts: Union[float, int],
    min_ts: Optional[Union[float, int]] = None,
    max_ts: Optional[Union[float, int]] = None
) -> bool:
    """
    Validate that a timestamp is within optional bounds.
    Assumes timestamp is Unix time (seconds since epoch).
    """
    if not isinstance(ts, (float, int)):
        return False
    if min_ts is not None and ts < min_ts:
        return False
    if max_ts is not None and ts > max_ts:
        return False
    return True

# ------------------------------------------------------------------------------
# Feature vector validation
# ------------------------------------------------------------------------------

def validate_feature_vector(
    vector: np.ndarray,
    expected_dim: int,
    allow_nan: bool = False
) -> bool:
    """
    Check that a feature vector has the correct shape and does not contain
    invalid values (unless explicitly allowed).
    """
    if not isinstance(vector, np.ndarray):
        return False
    if vector.shape != (expected_dim,):
        return False
    if not allow_nan and np.isnan(vector).any():
        return False
    if not np.isfinite(vector).all():
        return False
    return True

# ------------------------------------------------------------------------------
# Transaction event validation (dictionary-based)
# ------------------------------------------------------------------------------

REQUIRED_TRANSACTION_FIELDS = {
    'transaction_id': str,
    'user_id': str,
    'device_id': str,
    'ip_address': str,
    'merchant_id': str,
    'amount': (float, int),
    'timestamp_utc': (float, int),
    'currency': str,
    'payment_method': str,
}

def validate_transaction_event(data: Dict[str, Any]) -> bool:
    """
    Validate a raw transaction event dictionary.
    Raises ValidationError with details if invalid.
    """
    # Check all required fields exist
    missing = [f for f in REQUIRED_TRANSACTION_FIELDS if f not in data]
    if missing:
        raise ValidationError(f"Missing required fields: {missing}")

    # Type checks
    for field, expected_type in REQUIRED_TRANSACTION_FIELDS.items():
        value = data[field]
        if not isinstance(value, expected_type):
            raise ValidationError(
                f"Field '{field}' expected type {expected_type}, got {type(value)}"
            )

    # UUID format checks for IDs
    for id_field in ['transaction_id', 'user_id', 'device_id', 'merchant_id']:
        if not validate_uuid(data[id_field]):
            raise ValidationError(f"Field '{id_field}' is not a valid UUID: {data[id_field]}")

    # IP address basic format (simple regex)
    ip = data['ip_address']
    ip_pattern = re.compile(r'^\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3}$')
    if not ip_pattern.match(ip):
        raise ValidationError(f"Invalid IP address format: {ip}")

    # Amount must be positive
    if data['amount'] <= 0:
        raise ValidationError(f"Amount must be positive: {data['amount']}")

    # Timestamp sanity check (not in far future, not before 2020)
    now = datetime.utcnow().timestamp()
    if not validate_timestamp(data['timestamp_utc'], min_ts=1577836800, max_ts=now + 3600):
        raise ValidationError(f"Timestamp out of reasonable range: {data['timestamp_utc']}")

    # Currency code (ISO 4217, 3 letters)
    if not isinstance(data['currency'], str) or len(data['currency']) != 3:
        raise ValidationError(f"Invalid currency code: {data['currency']}")

    # Payment method should be one of known values
    valid_methods = {'credit_card', 'debit_card', 'paypal', 'bank_transfer', 'crypto'}
    if data['payment_method'] not in valid_methods:
        raise ValidationError(f"Unknown payment method: {data['payment_method']}")

    return True

# ------------------------------------------------------------------------------
# Subgraph structure validation (for PyG HeteroData)
# ------------------------------------------------------------------------------

try:
    from torch_geometric.data import HeteroData

    def validate_subgraph_structure(
        data: HeteroData,
        required_node_types: Optional[List[str]] = None,
        required_edge_types: Optional[List[tuple]] = None
    ) -> bool:
        """
        Validate that a HeteroData object contains the expected node/edge types
        and that tensors have correct shapes.
        """
        if required_node_types:
            missing_nodes = [nt for nt in required_node_types if nt not in data.node_types]
            if missing_nodes:
                raise ValidationError(f"Missing node types: {missing_nodes}")

        if required_edge_types:
            missing_edges = [et for et in required_edge_types if et not in data.edge_types]
            if missing_edges:
                raise ValidationError(f"Missing edge types: {missing_edges}")

        # Optional: check that each node type has 'x' tensor and degree tensor
        for nt in data.node_types:
            if not hasattr(data[nt], 'x'):
                raise ValidationError(f"Node type {nt} missing 'x' tensor")
            # x must be 2D
            if data[nt].x.dim() != 2:
                raise ValidationError(f"Node type {nt}.x must be 2D, got {data[nt].x.dim()}D")
            # If degree is present, must be 1D and same length
            if hasattr(data[nt], 'degree'):
                if data[nt].degree.dim() != 1:
                    raise ValidationError(f"Node type {nt}.degree must be 1D")
                if data[nt].degree.size(0) != data[nt].x.size(0):
                    raise ValidationError(
                        f"Node type {nt}.degree length {data[nt].degree.size(0)} "
                        f"does not match x length {data[nt].x.size(0)}"
                    )

        # Check edge indices
        for et in data.edge_types:
            if not hasattr(data[et], 'edge_index'):
                raise ValidationError(f"Edge type {et} missing 'edge_index'")
            if data[et].edge_index.dim() != 2 or data[et].edge_index.size(0) != 2:
                raise ValidationError(
                    f"Edge type {et}.edge_index must be [2, num_edges], "
                    f"got shape {data[et].edge_index.shape}"
                )

        return True

except ImportError:
    # If torch_geometric not available, define a stub that raises ImportError when used
    def validate_subgraph_structure(*args, **kwargs):
        raise ImportError("torch_geometric is not installed, cannot validate HeteroData")

# ------------------------------------------------------------------------------
# Ensemble of validators (if needed)
# ------------------------------------------------------------------------------

def validate_all(transaction: Dict, feature_vector: np.ndarray, expected_dim: int) -> bool:
    """
    Run multiple validations and return combined result.
    """
    try:
        validate_transaction_event(transaction)
        if not validate_feature_vector(feature_vector, expected_dim):
            raise ValidationError("Feature vector validation failed")
        return True
    except ValidationError:
        return False

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------