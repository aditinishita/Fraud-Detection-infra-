# fraud_ring/graph/importance_sampler.py
#
# Imports (no circular deps):
#   fraud_ring.graph.storage.NeighborEntry  (dataclass, no further deps)
#   fraud_ring.sre.metrics                  (prometheus counters)
# Nothing from fraud_ring.inference or fraud_ring.features.

from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Optional
from fraud_ring.sre.metrics import importance_sampler_ring_signal_ratio


@dataclass
class NeighborEntry:
    """
    Exact type contract for all neighbor-related operations.
    Returned by MultiTierGraph.get_edges() and consumed by ImportanceSampler.
    """
    neighbor_id:     str
    neighbor_type:   str
    neighbor_degree: int        # out-degree in hot tier; 0 if unknown
    edge_type:       str
    edge_features:   np.ndarray  # shape (3,): [time_delta_log, amount_ratio, is_new]
    edge_timestamp:  float       # unix seconds


class ImportanceSampler:
    """
    Importance-weighted neighbor sampling.
    Three mechanisms (applied multiplicatively):
      1. Inverse-degree weighting (GraphSAINT): 1/sqrt(degree+1)
      2. Edge-type weighting: ring-signal edges oversampled
      3. Degree-normalized attention coefficient (returned separately)

    Stateless: no external dependencies, no async, no side effects.
    Thread-safe: only reads self.EDGE_TYPE_WEIGHTS (frozen after init).
    """

    # Ring-signal edge types get higher sampling priority.
    # Non-ring types < 1.0 intentionally under-sampled relative to ring types.
    DEFAULT_EDGE_TYPE_WEIGHTS: Dict[str, float] = {
        "SHARED_BY":    3.0,   # primary ring signal: device shared across accounts
        "CO_MERCHANT":  2.5,   # secondary ring signal: coordinated merchant targeting
        "FROM_IP":      2.0,   # IP cluster — ring coordination signal
        "HAS_PHONE":    2.0,   # phone recycling — identity sharing
        "HAS_EMAIL":    1.5,   # email domain clustering
        "PERFORMED":    1.0,   # baseline transaction edge
        "TO_MERCHANT":  0.7,   # less discriminative in isolation
    }

    RING_SIGNAL_EDGE_TYPES = frozenset({
        "SHARED_BY", "CO_MERCHANT", "FROM_IP", "HAS_PHONE", "HAS_EMAIL"
    })

    def __init__(
        self,
        edge_type_weights: Optional[Dict[str, float]] = None,
        seed: Optional[int] = None,
    ) -> None:
        # Override defaults with any provided weights; merge (don't replace)
        self._weights: Dict[str, float] = {
            **self.DEFAULT_EDGE_TYPE_WEIGHTS,
            **(edge_type_weights or {}),
        }
        self._rng = np.random.default_rng(seed)

    def sample_neighbors(
        self,
        node_type:     str,
        node_id:       str,
        edge_type:     str,
        all_neighbors: List[NeighborEntry],
        budget:        int,
    ) -> List[NeighborEntry]:
        """
        Sample up to `budget` neighbors from `all_neighbors` using
        importance weighting.

        Control flow:
          1. Empty list → return []
          2. len <= budget → return all (skip probability math)
          3. Compute combined weights
          4. Normalize to probability distribution
          5. Degenerate case (all zero weights) → uniform fallback
          6. Sample without replacement
          7. Record ring-signal ratio metric

        Returns List[NeighborEntry], length = min(budget, len(all_neighbors)).
        Never raises.
        """
        if not all_neighbors:
            return []

        n = len(all_neighbors)
        if n <= budget:
            # No sampling needed — return all, still record metric
            ratio = self._ring_signal_ratio(all_neighbors)
            importance_sampler_ring_signal_ratio.observe(ratio)
            return all_neighbors

        type_weight = self._weights.get(edge_type, 1.0)

        # Combined weight: degree factor × edge-type factor
        raw_weights = np.array([
            (1.0 / math.sqrt(nbr.neighbor_degree + 1)) * type_weight
            for nbr in all_neighbors
        ], dtype=np.float64)

        total = raw_weights.sum()
        if total <= 0.0:
            # Degenerate: all degrees enormous or type_weight=0
            # Fall back to uniform sampling
            probs = np.ones(n, dtype=np.float64) / n
        else:
            probs = raw_weights / total

        # np.random.choice requires probs to sum to exactly 1.0
        # Floating point can cause sum slightly != 1 — normalize explicitly
        probs = probs / probs.sum()

        chosen = self._rng.choice(
            n,
            size=min(budget, n),
            replace=False,
            p=probs,
        )
        sampled = [all_neighbors[i] for i in chosen]

        # Record metric: what fraction of sampled neighbors are ring-signal types?
        ratio = self._ring_signal_ratio(sampled)
        importance_sampler_ring_signal_ratio.observe(ratio)

        return sampled

    def compute_degree_normalization(
        self, src_degree: int, dst_degree: int
    ) -> float:
        """
        GCN-style symmetric degree normalization coefficient.
        Applied to attention weights in HeteroAttentionConv before softmax.

        Formula: 1 / sqrt(max(src, 1) * max(dst, 1))
        Clamped to [1e-6, 1.0]:
          - lower bound prevents divide-by-zero
          - upper bound prevents amplifying attention for degree-0 nodes
            (which shouldn't exist but might appear during cold start)

        Called from HeteroAttentionConv.forward() once per edge.
        Not called from ImportanceSampler.sample_neighbors() —
        these are two separate mechanisms.
        """
        denom = math.sqrt(max(src_degree, 1) * max(dst_degree, 1))
        return float(min(1.0, max(1e-6, 1.0 / denom)))

    def _ring_signal_ratio(self, neighbors: List[NeighborEntry]) -> float:
        if not neighbors:
            return 0.0
        ring_count = sum(
            1 for n in neighbors if n.edge_type in self.RING_SIGNAL_EDGE_TYPES
        )
        return ring_count / len(neighbors)