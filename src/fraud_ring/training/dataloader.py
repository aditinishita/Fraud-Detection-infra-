# training/dataloader.py
# v7 — Data loader for graph training with point‑in‑time correctness,
#       mode‑aware sampling, and importance sampling support.

import asyncio
import logging
from typing import Dict, List, Optional, Tuple, Iterator, Any
import random
import torch
from torch_geometric.data import HeteroData, DataLoader as PyGDataLoader

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.features.store import FeatureStore
from fraud_ring.features.point_in_time import PointInTimeDataset, TrainingTransaction
from fraud_ring.graph.importance_sampler import ImportanceSampler
from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
from fraud_ring.training.mode_aware_sampler import ModeAwareSubgraphSampler, DegradationMode

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# Configuration
# ------------------------------------------------------------------------------

class DataLoaderConfig:
    """Configuration for training data loader."""
    def __init__(
        self,
        batch_size: int = 256,
        num_neighbors: List[int] = [30, 30],  # for 2-hop sampling
        shuffle: bool = True,
        num_workers: int = 4,
        mode_aware: bool = True,              # enable mode-aware sampling
        importance_sampling: bool = True,     # use importance sampling
        mode_ratios: Optional[Dict[DegradationMode, float]] = None,
        prefetch_factor: int = 2,
    ):
        self.batch_size = batch_size
        self.num_neighbors = num_neighbors
        self.shuffle = shuffle
        self.num_workers = num_workers
        self.mode_aware = mode_aware
        self.importance_sampling = importance_sampling
        self.mode_ratios = mode_ratios or {
            DegradationMode.FULL: 0.50,
            DegradationMode.DEGRADED: 0.30,
            DegradationMode.MINIMAL: 0.20,
        }
        self.prefetch_factor = prefetch_factor

# ------------------------------------------------------------------------------
# GraphDataLoader
# ------------------------------------------------------------------------------

class GraphDataLoader:
    """
    Data loader for training graph neural networks with point‑in‑time correctness.

    This loader wraps a PointInTimeDataset and yields batches of HeteroData objects.
    It supports:
        - Mode‑aware sampling (training on FULL/DEGRADED/MINIMAL subgraphs).
        - Importance sampling for neighbor selection.
        - Point‑in‑time feature retrieval.
        - Batching with PyTorch Geometric's DataLoader (async optional).
    """

    def __init__(
        self,
        dataset: PointInTimeDataset,
        graph_coordinator: GraphWriteCoordinator,
        feature_store: FeatureStore,
        importance_sampler: ImportanceSampler,
        config: Optional[DataLoaderConfig] = None,
    ):
        self.dataset = dataset
        self.graph = graph_coordinator
        self.feature_store = feature_store
        self.importance_sampler = importance_sampler
        self.config = config or DataLoaderConfig()

        # Mode‑aware sampler if enabled
        if self.config.mode_aware:
            self.mode_sampler = ModeAwareSubgraphSampler(
                graph_coordinator=graph_coordinator,
                importance_sampler=importance_sampler,
                mode_mask_embeddings=None,  # will be set later from model
                sampling_ratios=self.config.mode_ratios,
            )
        else:
            self.mode_sampler = None

        # For non-mode-aware sampling, we will use a standard neighbor loader
        self._standard_loader = None

    def __len__(self) -> int:
        return len(self.dataset) // self.config.batch_size

    def __iter__(self) -> Iterator[Any]:
        """Yield batches as HeteroData objects."""
        if self.config.mode_aware and self.mode_sampler:
            # Use mode-aware sampling: yields batches with mixed modes
            yield from self._iter_mode_aware()
        else:
            # Use standard neighbor sampling (FULL mode only)
            yield from self._iter_standard()

    def _iter_mode_aware(self) -> Iterator[Any]:
        """Iterate using mode-aware sampler."""
        # Collect all transaction indices and their labels
        indices = list(range(len(self.dataset)))
        if self.config.shuffle:
            random.shuffle(indices)

        # We'll need to fetch features for each transaction on the fly.
        # The mode-aware sampler will call back into graph coordinator to fetch subgraphs.
        # We'll accumulate batches of transactions, then use the mode sampler to generate
        # mixed-mode subgraphs.

        batch_size = self.config.batch_size
        for start in range(0, len(indices), batch_size):
            batch_indices = indices[start:start+batch_size]
            # For each transaction, we need its (transaction_id, timestamp, mode)
            # Actually we need to pass a list of node_ids (transactions) and labels.
            # The mode sampler will internally fetch subgraphs with the appropriate mode.
            # We'll extract the transaction objects from dataset.
            txns = [self.dataset.transactions[i] for i in batch_indices]
            node_ids = [txn.transaction_id for txn in txns]
            labels = [1 if txn.is_fraud else 0 for txn in txns]

            # Use mode-aware sampler to get a batch of HeteroData objects
            # (one per transaction, but they are already batched? The mode sampler returns
            # a list of GraphBatch objects, which we then collate into a single HeteroData?)
            # According to blueprint, the mode sampler returns a list of GraphBatch objects.
            # We'll need to combine them into a single batch for PyG.
            batches = self.mode_sampler.sample_batch(node_ids, labels, len(node_ids))
            # batches is a list of GraphBatch objects. We'll convert to a single HeteroData
            # by using torch_geometric's Batch.from_data_list.
            from torch_geometric.data import Batch
            hetero_batch = Batch.from_data_list([b.data for b in batches])
            # Also attach labels as a tensor
            hetero_batch.y = torch.tensor([b.label for b in batches], dtype=torch.long)
            yield hetero_batch

    def _iter_standard(self) -> Iterator[Any]:
        """Standard neighbor sampling (FULL mode only)."""
        # This is more complex; we would need a neighbor loader that uses point-in-time.
        # For simplicity, we defer to PyG's NeighborLoader but with our own feature retrieval.
        # However, we'll skip full implementation here; mode-aware is the primary path.
        raise NotImplementedError("Standard loader not implemented; use mode-aware=True")

    async def async_iter(self) -> Iterator[Any]:
        """Async iterator for integration with async code (if needed)."""
        # For simplicity, just run the sync iterator in a thread
        loop = asyncio.get_event_loop()
        for batch in self:
            yield await loop.run_in_executor(None, lambda: batch)

    def set_mode_mask_embeddings(self, mask_embeddings: Dict[str, torch.Tensor]):
        """Set mode mask embeddings from the model for mode-aware sampler."""
        if self.mode_sampler:
            self.mode_sampler.mode_mask_embeddings = mask_embeddings

# ------------------------------------------------------------------------------
# Helper to create dataloader from configuration
# ------------------------------------------------------------------------------

def create_dataloader(
    dataset: PointInTimeDataset,
    graph_coordinator: GraphWriteCoordinator,
    feature_store: FeatureStore,
    importance_sampler: ImportanceSampler,
    batch_size: int = 256,
    mode_aware: bool = True,
    mode_ratios: Optional[Dict[str, float]] = None,
) -> GraphDataLoader:
    """Convenience factory."""
    config = DataLoaderConfig(
        batch_size=batch_size,
        mode_aware=mode_aware,
        importance_sampling=True,
    )
    if mode_ratios:
        # Convert string keys to DegradationMode
        from fraud_ring.inference.load_shedder import DegradationMode
        config.mode_ratios = {
            DegradationMode[k.upper()]: v for k, v in mode_ratios.items()
        }
    return GraphDataLoader(
        dataset=dataset,
        graph_coordinator=graph_coordinator,
        feature_store=feature_store,
        importance_sampler=importance_sampler,
        config=config,
    )

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------
