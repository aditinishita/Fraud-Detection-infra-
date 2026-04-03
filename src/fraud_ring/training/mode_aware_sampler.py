# training/mode_aware_sampler.py
# v7 — Mode‑aware subgraph sampler for training across FULL/DEGRADED/MINIMAL modes

import random
import logging
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import torch
import numpy as np

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.graph.write_coordinator import GraphWriteCoordinator
from fraud_ring.graph.importance_sampler import ImportanceSampler
from fraud_ring.inference.load_shedder import DegradationMode

logger = logging.getLogger(__name__)

# ------------------------------------------------------------------------------
# GraphBatch: container for a single training example
# ------------------------------------------------------------------------------

@dataclass
class GraphBatch:
    """Container for a single graph sample with its label and mode."""
    data: Any                     # PyG HeteroData object
    label: int                    # 0/1 fraud label
    mode: DegradationMode
    node_id: str                  # transaction_id

# ------------------------------------------------------------------------------
# ModeAwareSubgraphSampler
# ------------------------------------------------------------------------------

class ModeAwareSubgraphSampler:
    """
    Generates training batches with subgraphs sampled from different modes.

    For each transaction in the batch, it randomly selects a mode according to
    configurable sampling ratios (default: 50% FULL, 30% DEGRADED, 20% MINIMAL)
    and fetches the corresponding subgraph (with mode‑specific truncation).

    It also applies mode‑masking by replacing missing node features with learned
    mask embeddings (mode_mask_embeddings) and appends the mode_id feature to the
    transaction node's feature vector (column 11, normalized to [0,1]).
    """

    def __init__(
        self,
        graph_coordinator: GraphWriteCoordinator,
        importance_sampler: ImportanceSampler,
        mode_mask_embeddings: Optional[Dict[str, torch.Tensor]] = None,
        sampling_ratios: Optional[Dict[DegradationMode, float]] = None,
    ):
        self.graph = graph_coordinator
        self.importance_sampler = importance_sampler
        self.mode_mask_embeddings = mode_mask_embeddings or {}
        self.sampling_ratios = sampling_ratios or {
            DegradationMode.FULL: 0.50,
            DegradationMode.DEGRADED: 0.30,
            DegradationMode.MINIMAL: 0.20,
        }
        # Normalize ratios
        total = sum(self.sampling_ratios.values())
        if total != 1.0:
            self.sampling_ratios = {k: v/total for k, v in self.sampling_ratios.items()}

        # Statistics for per-mode AUC tracking (will be updated during validation)
        self.mode_auc_history: Dict[DegradationMode, List[float]] = {
            mode: [] for mode in self.sampling_ratios.keys()
        }

    def sample_batch(
        self,
        node_ids: List[str],
        labels: List[int],
        batch_size: int,
    ) -> List[GraphBatch]:
        """
        Generate a batch of subgraphs with modes sampled according to ratios.

        Args:
            node_ids: List of transaction IDs.
            labels: Corresponding fraud labels.
            batch_size: Number of examples to generate (may be larger than len(node_ids);
                       if so, it will sample with replacement).

        Returns:
            List of GraphBatch objects.
        """
        if len(node_ids) != len(labels):
            raise ValueError("node_ids and labels must have same length")

        # Determine how many examples to take from each mode
        mode_counts = {}
        remaining = batch_size
        for mode, ratio in sorted(self.sampling_ratios.items(), key=lambda x: x[1], reverse=True):
            count = int(batch_size * ratio)
            if count > remaining:
                count = remaining
            mode_counts[mode] = count
            remaining -= count
        # If any leftover, assign to FULL (most likely)
        if remaining > 0:
            mode_counts[DegradationMode.FULL] = mode_counts.get(DegradationMode.FULL, 0) + remaining

        # Sample indices for each mode
        batches = []
        for mode, count in mode_counts.items():
            if count == 0:
                continue
            # Sample indices with replacement if needed
            indices = random.choices(range(len(node_ids)), k=count)
            for idx in indices:
                txn_id = node_ids[idx]
                label = labels[idx]
                # Fetch subgraph with this mode
                # We need the timestamp; we assume graph coordinator knows it.
                # In training, we pass as_of=None, meaning the graph will use the transaction's
                # own timestamp for point-in-time correctness.
                subgraph = self.graph.get_neighborhood(
                    transaction_id=txn_id,
                    mode=mode,
                    as_of=None,  # will use transaction's timestamp
                )
                # Apply mode‑specific masking (replace missing nodes with mask embeddings)
                subgraph = self._apply_mode_mask(subgraph, mode)
                # Append mode_id feature to transaction node features
                subgraph = self._append_mode_id(subgraph, mode)
                batches.append(GraphBatch(
                    data=subgraph,
                    label=label,
                    mode=mode,
                    node_id=txn_id,
                ))
        return batches

    def _apply_mode_mask(
        self,
        subgraph: Any,
        mode: DegradationMode,
    ) -> Any:
        """
        Apply mode‑specific masking to the subgraph.

        For MINIMAL mode:
            - Remove device, ip, merchant nodes entirely (or replace with mask embedding).
        For DEGRADED mode:
            - Keep all node types, but nodes that are only reachable via 2-hop are replaced
              with mask embedding (not implemented here; we assume graph coordinator
              already truncated the subgraph to 1-hop for DEGRADED mode).
        For FULL mode: no masking.

        This method modifies the subgraph in place.
        """
        if mode == DegradationMode.FULL:
            return subgraph

        # For MINIMAL: we expect only transaction and user nodes.
        if mode == DegradationMode.MINIMAL:
            # Remove any node types other than transaction and user
            # We'll just keep transaction and user; others are not in the subgraph.
            # But if they are present, we can set their features to mask embedding.
            # However, the graph coordinator should have already truncated the subgraph
            # to only user and transaction. So we just ensure any other nodes are removed
            # or masked.
            # For simplicity, we'll keep only transaction and user.
            # We need to know the structure; assume HeteroData object.
            node_types_to_keep = ["transaction", "user"]
            # Remove other node types
            for nt in list(subgraph.node_types):
                if nt not in node_types_to_keep:
                    del subgraph[nt]
            # Also need to remove edges involving removed node types
            for et in list(subgraph.edge_types):
                src, rel, dst = et
                if src not in node_types_to_keep or dst not in node_types_to_keep:
                    del subgraph[et]
            return subgraph

        # For DEGRADED: we keep all node types, but any node that is only present via 2-hop
        # (i.e., not directly connected to the transaction) should be replaced with mask embedding.
        # Since the graph coordinator already truncated to 1-hop for DEGRADED, we don't have 2-hop nodes.
        # So we can skip masking.
        return subgraph

    def _append_mode_id(
        self,
        subgraph: Any,
        mode: DegradationMode,
    ) -> Any:
        """
        Append the mode_id feature to the transaction node's feature vector.

        The mode_id is a float normalized to [0,1]:
            0.25 = FULL
            0.5  = DEGRADED
            0.75 = MINIMAL
            1.0  = FALLBACK (not used in training)

        This must be appended as column 11 (zero-indexed) of the transaction features,
        which should be 12-dimensional in total.
        """
        # Determine mode_id value
        if mode == DegradationMode.FULL:
            mode_id = 0.25
        elif mode == DegradationMode.DEGRADED:
            mode_id = 0.5
        elif mode == DegradationMode.MINIMAL:
            mode_id = 0.75
        else:
            mode_id = 1.0  # FALLBACK

        # Check if transaction node exists
        if not hasattr(subgraph, "transaction") or not hasattr(subgraph.transaction, "x"):
            logger.warning("Subgraph has no transaction node, cannot append mode_id")
            return subgraph

        # Get current transaction features
        x = subgraph.transaction.x
        # If x is not 2D (e.g., [num_nodes, dim]), handle accordingly
        # For a single transaction, x shape is [1, dim]
        # mode_id should be a scalar appended to each row
        mode_tensor = torch.full((x.size(0), 1), mode_id, dtype=x.dtype, device=x.device)
        # Concatenate along feature dimension
        new_x = torch.cat([x, mode_tensor], dim=1)
        subgraph.transaction.x = new_x
        return subgraph

    def validate_per_mode_auc(
        self,
        model: Any,
        val_batches: List[GraphBatch],
    ) -> Dict[DegradationMode, float]:
        """
        Evaluate the model on a validation set and compute AUC per mode.

        This is used during training to monitor performance of each mode and
        potentially adjust sampling ratios.

        Args:
            model: Trained model with a forward method that accepts HeteroData.
            val_batches: List of GraphBatch objects (validation set).

        Returns:
            Dict mapping mode to AUC.
        """
        from sklearn.metrics import roc_auc_score
        import numpy as np

        # Group predictions by mode
        mode_scores: Dict[DegradationMode, List[float]] = {mode: [] for mode in self.sampling_ratios.keys()}
        mode_labels: Dict[DegradationMode, List[int]] = {mode: [] for mode in self.sampling_ratios.keys()}

        model.eval()
        with torch.no_grad():
            for batch in val_batches:
                data = batch.data
                # Forward pass
                output = model(data)
                # Output shape [num_transactions, 1]; we assume single transaction per batch?
                # In our batch construction, each GraphBatch contains a single subgraph with one transaction.
                # So output should be [1, 1]
                score = torch.sigmoid(output).item()
                mode_scores[batch.mode].append(score)
                mode_labels[batch.mode].append(batch.label)

        # Compute AUC per mode
        auc_per_mode = {}
        for mode, scores in mode_scores.items():
            labels = mode_labels[mode]
            if len(set(labels)) < 2:
                # Not enough classes to compute AUC
                auc = 0.5
            else:
                auc = roc_auc_score(labels, scores)
            auc_per_mode[mode] = auc
            self.mode_auc_history[mode].append(auc)

        return auc_per_mode

    def adjust_sampling_ratios(
        self,
        per_mode_auc: Dict[DegradationMode, float],
        min_auc: Dict[DegradationMode, float] = None,
    ) -> bool:
        """
        Adjust sampling ratios if any mode's AUC is below threshold.

        The minimum thresholds are:
            FULL: 0.96
            DEGRADED: 0.94
            MINIMAL: 0.90

        If MINIMAL < 0.90, increase its ratio by 0.05, decrease FULL by 0.05.
        If DEGRADED < 0.94, increase its ratio by 0.05, decrease FULL by 0.05.
        If multiple modes underperform, adjust each proportionally.

        Returns:
            True if ratios were changed, False otherwise.
        """
        if min_auc is None:
            min_auc = {
                DegradationMode.FULL: 0.96,
                DegradationMode.DEGRADED: 0.94,
                DegradationMode.MINIMAL: 0.90,
            }

        # Determine which modes need more samples
        adjustments = {}
        for mode, auc in per_mode_auc.items():
            if auc < min_auc.get(mode, 0.0):
                adjustments[mode] = 0.05  # increase by 5%

        if not adjustments:
            return False

        # Adjust ratios: increase underperforming modes, decrease FULL (or others)
        total_increase = sum(adjustments.values())
        # We'll subtract from FULL first, then other modes if needed
        new_ratios = self.sampling_ratios.copy()

        # Decrease from FULL
        if DegradationMode.FULL in new_ratios:
            decrease = min(total_increase, new_ratios[DegradationMode.FULL] - 0.05)  # leave at least 0.05
            new_ratios[DegradationMode.FULL] -= decrease
            total_increase -= decrease

        # If still need to decrease, take from other modes (excluding those being increased)
        if total_increase > 0:
            other_modes = [m for m in new_ratios if m not in adjustments]
            for mode in other_modes:
                if total_increase <= 0:
                    break
                dec = min(total_increase, new_ratios[mode] - 0.05)
                new_ratios[mode] -= dec
                total_increase -= dec

        # Now add to underperforming modes
        for mode, inc in adjustments.items():
            new_ratios[mode] = min(new_ratios.get(mode, 0.0) + inc, 0.8)  # cap at 0.8

        # Normalize to sum to 1
        total = sum(new_ratios.values())
        if total > 0:
            new_ratios = {k: v/total for k, v in new_ratios.items()}
        else:
            new_ratios = self.sampling_ratios  # fallback

        self.sampling_ratios = new_ratios
        logger.info(f"Adjusted sampling ratios: {self.sampling_ratios}")
        return True

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------

