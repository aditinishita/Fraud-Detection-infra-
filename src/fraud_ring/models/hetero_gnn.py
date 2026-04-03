# models/hetero_gnn.py
# v7 — Heterogeneous GNN model with mode‑aware features and degree‑normalized attention

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.data import HeteroData
from typing import Dict, List, Optional, Tuple, Union, Any

# ------------------------------------------------------------------------------
# Internal imports
# ------------------------------------------------------------------------------

from fraud_ring.models.layers import HeteroAttentionConv

# ------------------------------------------------------------------------------
# HeteroGNN: Main model for fraud ring detection
# ------------------------------------------------------------------------------

class HeteroGNN(nn.Module):
    """
    Heterogeneous Graph Neural Network for fraud detection.

    Architecture (v7):
      - Input: node features per type (transaction: 12-dim, user: 8-dim, device: 6-dim,
               ip: 8-dim, merchant: 5-dim, phone: 3-dim, email_domain: 3-dim)
      - Two layers of HeteroAttentionConv with degree normalization
      - Skip connections
      - Final MLP for transaction node classification

    Key v7 features:
      - mode_id feature appended to transaction node (column 11, normalized [0,1])
      - mode_mask_embeddings for node types that may be absent in MINIMAL/DEGRADED modes
      - Degree‑normalized attention in each conv layer
      - Supports training with mode‑aware augmentation
    """

    def __init__(
        self,
        node_types: List[str],
        edge_types: List[Tuple[str, str, str]],
        hidden_dim: int = 64,
        num_layers: int = 2,
        heads: int = 4,
        dropout: float = 0.1,
        input_dims: Optional[Dict[str, int]] = None,
        output_dim: int = 1,  # binary classification
        degree_normalization: bool = True,
        mode_mask_embedding_dim: int = 64,  # same as hidden_dim
    ):
        super().__init__()

        self.node_types = node_types
        self.edge_types = edge_types
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        self.heads = heads
        self.dropout = dropout
        self.degree_normalization = degree_normalization

        # Default input dimensions (from FeatureStore descriptors)
        if input_dims is None:
            input_dims = {
                "transaction": 12,
                "user": 8,
                "device": 6,
                "ip": 8,
                "merchant": 5,
                "phone": 3,
                "email_domain": 3,
            }
        self.input_dims = input_dims

        # Output dimensions per node type (all go to hidden_dim except transaction which goes to hidden_dim as well)
        # But transaction will be used for final classification, so it also goes to hidden_dim.
        out_dims = {nt: hidden_dim for nt in node_types}

        # Encoders: project each node type to hidden_dim (if input dim != hidden_dim)
        self.node_encoders = nn.ModuleDict()
        for nt in node_types:
            if input_dims[nt] != hidden_dim:
                self.node_encoders[nt] = nn.Linear(input_dims[nt], hidden_dim)
            else:
                self.node_encoders[nt] = nn.Identity()

        # Mode mask embeddings: trainable vectors for node types that can be masked
        # These are used when a node type is absent in the subgraph due to mode truncation.
        # Each mask embedding is of shape (hidden_dim,)
        self.mode_mask_embeddings = nn.ParameterDict({
            nt: nn.Parameter(torch.randn(hidden_dim) * 0.1)
            for nt in ["device", "ip", "merchant", "phone", "email_domain"]
            if nt in node_types
        })

        # Convolutional layers
        self.convs = nn.ModuleList()
        for i in range(num_layers):
            # For first layer, input dims are hidden_dim for all (after encoder)
            in_dims = {nt: hidden_dim for nt in node_types}
            conv = HeteroAttentionConv(
                in_channels_dict=in_dims,
                out_channels_dict=out_dims,
                edge_types=edge_types,
                heads=heads,
                concat=True,  # concatenate heads
                dropout=dropout,
                bias=True,
                degree_normalization=degree_normalization,
                edge_type_wise=True,
            )
            self.convs.append(conv)

        # Skip projection if hidden_dim changes? We'll use linear if needed.
        self.skip_proj = nn.ModuleDict({
            nt: nn.Linear(hidden_dim, hidden_dim) if hidden_dim != hidden_dim else nn.Identity()
            for nt in node_types
        })

        # Final classifier for transaction nodes
        self.classifier = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim // 2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, output_dim),
        )

        self.reset_parameters()

    def reset_parameters(self):
        """Initialize parameters."""
        for module in self.modules():
            if hasattr(module, 'reset_parameters'):
                module.reset_parameters()
        # Initialize mask embeddings with small random values
        for nt, param in self.mode_mask_embeddings.items():
            nn.init.normal_(param, mean=0.0, std=0.1)

    def forward(
        self,
        data: HeteroData,
        node_degrees: Optional[Dict[str, torch.Tensor]] = None,
    ) -> torch.Tensor:
        """
        Forward pass.

        Args:
            data: HeteroData object containing:
                - x_dict: node features per type
                - edge_index_dict: edge indices per type
                Optionally:
                - node_degrees: per node degrees (if not passed separately)
            node_degrees: Optional precomputed node degrees per type.

        Returns:
            transaction_scores: Shape (num_transactions, 1) logits.
        """
        x_dict = data.x_dict
        edge_index_dict = data.edge_index_dict

        # If node_degrees not provided, try to extract from data
        if node_degrees is None and hasattr(data, 'node_degrees'):
            node_degrees = data.node_degrees
        # Note: node_degrees is used only for degree normalization in conv layers

        # Apply node encoders
        h_dict = {}
        for nt in self.node_types:
            if nt in x_dict:
                h = self.node_encoders[nt](x_dict[nt])
                h_dict[nt] = h
            else:
                # Node type not present in this subgraph (e.g., phone missing)
                # Use mode mask embedding if available, otherwise zeros.
                if nt in self.mode_mask_embeddings:
                    # We need to create a tensor of appropriate size (batch size = 0? Actually if missing, there are no nodes)
                    # But in mode-aware training, we might have zero nodes of a type. The dataloader should handle this.
                    # For now, we assume that if a node type is missing, it has zero nodes, so we don't need features.
                    pass

        # Convolutional layers with residual connections
        for i, conv in enumerate(self.convs):
            new_h_dict = conv(h_dict, edge_index_dict, node_degrees)
            # Residual connection (if shapes match)
            for nt in new_h_dict:
                if nt in h_dict and h_dict[nt].shape == new_h_dict[nt].shape:
                    new_h_dict[nt] = new_h_dict[nt] + h_dict[nt]
                # Otherwise, just use new_h_dict (no residual)
            h_dict = new_h_dict
            # Apply dropout and activation
            for nt in h_dict:
                h_dict[nt] = F.relu(h_dict[nt])
                h_dict[nt] = F.dropout(h_dict[nt], p=self.dropout, training=self.training)

        # Get transaction node representations
        if "transaction" not in h_dict:
            raise ValueError("No transaction nodes in the graph")
        transaction_h = h_dict["transaction"]  # [num_transactions, hidden_dim]

        # Classify
        scores = self.classifier(transaction_h)  # [num_transactions, 1]

        return scores

    def predict_proba(self, data: HeteroData) -> torch.Tensor:
        """Return probabilities (sigmoid of logits)."""
        logits = self.forward(data)
        return torch.sigmoid(logits)

    def get_attention_weights(self, data: HeteroData) -> Dict[Tuple, torch.Tensor]:
        """
        Extract attention weights for explainability.
        This requires modifying the forward pass to return attention weights.
        For simplicity, not implemented here.
        """
        raise NotImplementedError("Attention weight extraction not implemented")


# ------------------------------------------------------------------------------
# Model factory
# ------------------------------------------------------------------------------

def create_model(
    node_types: List[str],
    edge_types: List[Tuple[str, str, str]],
    hidden_dim: int = 64,
    num_layers: int = 2,
    heads: int = 4,
    dropout: float = 0.1,
    input_dims: Optional[Dict[str, int]] = None,
    degree_normalization: bool = True,
) -> HeteroGNN:
    """Create a HeteroGNN instance with given parameters."""
    return HeteroGNN(
        node_types=node_types,
        edge_types=edge_types,
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        heads=heads,
        dropout=dropout,
        input_dims=input_dims,
        degree_normalization=degree_normalization,
    )

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------