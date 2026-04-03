# features/point_in_time.py
# v7 — Point‑in‑time correct dataset assembly for training and validation

import time
import logging
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple, Any, Iterator
from datetime import datetime, timedelta
import random
import numpy as np

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.sre.tracing import trace_span, get_tracer
from fraud_ring.utils.watermark import WatermarkTracker, is_too_late
from fraud_ring.features.store import FeatureStore

logger = logging.getLogger(__name__)
tracer = get_tracer(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

@dataclass
class PointInTimeConfig:
    """Configuration for point‑in‑time dataset assembly."""
    # How far before each transaction to consider for feature computation
    lookback_days: int = 30
    # Minimum time difference between transaction and any future label (for leakage prevention)
    min_future_gap_seconds: float = 0.0
    # Whether to use watermark for late event filtering
    use_watermark: bool = True
    # Allowed lateness for events (if watermark used)
    allowed_lateness_seconds: float = 60.0

# ------------------------------------------------------------------------------
# Transaction record for training
# ------------------------------------------------------------------------------

@dataclass
class TrainingTransaction:
    """A transaction with its label and metadata for training."""
    transaction_id: str
    user_id: str
    device_id: str
    ip_address: str
    merchant_id: str
    amount: float
    timestamp: float
    is_fraud: bool  # ground truth label
    features_as_of: Optional[Dict[str, Any]] = None  # precomputed features at timestamp

# ------------------------------------------------------------------------------
# PointInTimeDataset: provides point‑in‑time correct samples
# ------------------------------------------------------------------------------

class PointInTimeDataset:
    """
    Provides training samples with strict point‑in‑time correctness.

    For each transaction, it ensures that any feature used (user history, device statistics)
    is computed using only data available before that transaction's timestamp.
    This prevents future leakage during training.

    The dataset can be built from a list of transactions (e.g., from a database) and
    will, for each sample, retrieve the state of the graph as of that timestamp.
    """

    def __init__(
        self,
        transactions: List[TrainingTransaction],
        feature_store: FeatureStore,
        config: Optional[PointInTimeConfig] = None,
    ):
        self.transactions = sorted(transactions, key=lambda x: x.timestamp)  # chronological
        self.feature_store = feature_store
        self.config = config or PointInTimeConfig()

        # Watermark tracker for optional late event filtering
        if self.config.use_watermark:
            self.watermark = WatermarkTracker(allowed_lateness_seconds=self.config.allowed_lateness_seconds)
        else:
            self.watermark = None

        # Build index by user/device etc. for efficient history retrieval? Not needed here.

    def __len__(self) -> int:
        return len(self.transactions)

    def __getitem__(self, idx: int) -> Tuple[Dict[str, Any], int]:
        """
        Get a single training sample (features, label) with point‑in‑time correctness.
        Returns:
            - features dict (to be converted to HeteroData by dataloader)
            - label (0/1)
        """
        txn = self.transactions[idx]
        as_of = txn.timestamp

        # Update watermark if used
        if self.watermark:
            self.watermark.update(as_of)
            if is_too_late(as_of, self.watermark.watermark(), self.config.allowed_lateness_seconds):
                logger.debug(f"Transaction {txn.transaction_id} at {as_of} is too late, may be filtered")

        # Fetch features for each entity as of this timestamp
        # This is done by the feature store which respects point-in-time.
        # We'll collect node features into a dictionary.

        features = {
            "transaction": {
                "id": txn.transaction_id,
                "amount": txn.amount,
                "timestamp": txn.timestamp,
                # Other transaction-level features will be computed by FeatureComputer
            },
            "user": {"id": txn.user_id},
            "device": {"id": txn.device_id},
            "ip": {"id": txn.ip_address},
            "merchant": {"id": txn.merchant_id},
        }

        # In a real implementation, we would call FeatureComputer to get actual feature vectors.
        # But to avoid circular imports, we leave that to the dataloader.
        # Here we just return the raw IDs and timestamp; the dataloader will use FeatureComputer
        # to get the vectors.

        return features, (1 if txn.is_fraud else 0)

    def get_chronological_batches(
        self,
        batch_size: int,
        shuffle: bool = False,
    ) -> Iterator[List[Tuple[Dict, int]]]:
        """
        Yield batches in chronological order (important for time‑based validation).
        If shuffle=True, shuffle within each batch? Not recommended for time series.
        """
        indices = list(range(len(self.transactions)))
        if shuffle:
            random.shuffle(indices)

        for i in range(0, len(indices), batch_size):
            batch_indices = indices[i:i+batch_size]
            batch = [self.__getitem__(idx) for idx in batch_indices]
            yield batch

    # --------------------------------------------------------------------------
    # Validation split helpers
    # --------------------------------------------------------------------------

    def train_val_split(
        self,
        val_ratio: float = 0.2,
        time_based: bool = True,
    ) -> Tuple['PointInTimeDataset', 'PointInTimeDataset']:
        """
        Split dataset into training and validation sets.
        If time_based=True, uses the last val_ratio of transactions by time.
        Otherwise, random split (not recommended for time series).
        """
        if time_based:
            # Use last val_ratio of transactions
            split_idx = int(len(self.transactions) * (1 - val_ratio))
            train_txns = self.transactions[:split_idx]
            val_txns = self.transactions[split_idx:]
        else:
            # Random split
            indices = list(range(len(self.transactions)))
            random.shuffle(indices)
            split_idx = int(len(self.transactions) * (1 - val_ratio))
            train_indices = indices[:split_idx]
            val_indices = indices[split_idx:]
            train_txns = [self.transactions[i] for i in train_indices]
            val_txns = [self.transactions[i] for i in val_indices]

        return (
            PointInTimeDataset(train_txns, self.feature_store, self.config),
            PointInTimeDataset(val_txns, self.feature_store, self.config)
        )

# ------------------------------------------------------------------------------
# Factory to create dataset from database
# ------------------------------------------------------------------------------

async def create_dataset_from_db(
    db_connection,
    feature_store: FeatureStore,
    start_time: Optional[float] = None,
    end_time: Optional[float] = None,
    limit: Optional[int] = None,
) -> PointInTimeDataset:
    """
    Load transactions from a database and create a PointInTimeDataset.
    This is a placeholder; actual implementation depends on storage.
    """
    # Example: query transactions with labels
    query = "SELECT transaction_id, user_id, device_id, ip_address, merchant_id, amount, timestamp, is_fraud FROM transactions"
    conditions = []
    if start_time:
        conditions.append(f"timestamp >= {start_time}")
    if end_time:
        conditions.append(f"timestamp <= {end_time}")
    if conditions:
        query += " WHERE " + " AND ".join(conditions)
    query += " ORDER BY timestamp"
    if limit:
        query += f" LIMIT {limit}"

    # Execute query (pseudo-code)
    cursor = await db_connection.execute(query)
    rows = await cursor.fetchall()

    transactions = []
    for row in rows:
        txn = TrainingTransaction(
            transaction_id=row['transaction_id'],
            user_id=row['user_id'],
            device_id=row['device_id'],
            ip_address=row['ip_address'],
            merchant_id=row['merchant_id'],
            amount=row['amount'],
            timestamp=row['timestamp'],
            is_fraud=bool(row['is_fraud']),
        )
        transactions.append(txn)

    return PointInTimeDataset(transactions, feature_store)

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------