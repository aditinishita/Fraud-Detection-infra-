# models/layers.py
# v7 — Graph neural network layers with degree‑normalized attention and heterophily support

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.utils import softmax, add_self_loops, degree
from typing import Dict, Optional, Tuple, Union, List
import math

# ------------------------------------------------------------------------------
# HeteroAttentionConv: Heterogeneous attention convolution with degree normalization
# ------------------------------------------------------------------------------

class HeteroAttentionConv(MessagePassing):
    """
    Heterogeneous graph attention convolution with symmetric degree normalization.

    This layer implements attention between different node types, with two key
    enhancements from v7:
      1. Edge‑type specific transformations (separate linear layers per edge type).
      2. Degree‑normalized attention weights: before softmax, each attention logit
         is divided by sqrt(degree_src * degree_dst) to prevent hub nodes from
         dominating the aggregation (GCN‑style symmetric normalization applied to
         attention).

    The layer expects input features for each node type and produces output
    features for each node type (same dimensions per type, but can vary across types).

    Args:
        in_channels_dict: Dictionary mapping node type -> input feature dimension.
        out_channels_dict: Dictionary mapping node type -> output feature dimension.
        edge_types: List of edge types as tuples (src_type, edge_type, dst_type).
        heads: Number of attention heads.
        concat: If True, concatenate head outputs; otherwise average.
        dropout: Dropout probability on attention weights.
        bias: Whether to use bias in linear layers.
        degree_normalization: Whether to apply degree normalization to attention weights.
        edge_type_wise: If True, use separate linear transformations per edge type.
    """

    def __init__(
        self,
        in_channels_dict: Dict[str, int],
        out_channels_dict: Dict[str, int],
        edge_types: List[Tuple[str, str, str]],
        heads: int = 1,
        concat: bool = True,
        dropout: float = 0.0,
        bias: bool = True,
        degree_normalization: bool = True,
        edge_type_wise: bool = True,
    ):
        super().__init__(node_dim=0, aggr='add')  # 'add' aggregation

        self.in_channels_dict = in_channels_dict
        self.out_channels_dict = out_channels_dict
        self.edge_types = edge_types
        self.heads = heads
        self.concat = concat
        self.dropout = dropout
        self.degree_normalization = degree_normalization

        # Linear transformations for each node type (for self-attention query/key)
        # We'll have one linear per node type that projects to out_channels * heads
        self.lin_query = nn.ModuleDict()
        self.lin_key = nn.ModuleDict()
        for node_type, in_dim in in_channels_dict.items():
            out_dim = out_channels_dict.get(node_type, 64)  # default if not specified
            # For attention, we need to project to heads * out_dim for query/key
            # We'll store the output dimension for later splitting
            self.lin_query[node_type] = nn.Linear(in_dim, heads * out_dim, bias=bias)
            self.lin_key[node_type] = nn.Linear(in_dim, heads * out_dim, bias=bias)

        # Edge‑type specific linear for value (if edge_type_wise)
        if edge_type_wise:
            self.lin_value = nn.ModuleDict()
            for src_type, edge_type, dst_type in edge_types:
                # Value transformation uses source node features, projects to dst_type output
                in_dim = in_channels_dict[src_type]
                out_dim = out_channels_dict.get(dst_type, 64)
                self.lin_value[f"{src_type}__{edge_type}__{dst_type}"] = nn.Linear(
                    in_dim, heads * out_dim, bias=bias
                )
        else:
            # Share value transformation across edge types? Not implemented.
            # We'll use per-source-type linear.
            self.lin_value = nn.ModuleDict()
            for src_type in in_channels_dict.keys():
                out_dim = out_channels_dict.get(src_type, 64)
                self.lin_value[src_type] = nn.Linear(in_channels_dict[src_type], heads * out_dim, bias=bias)

        # Attention parameter (per head, per edge type) if using additive attention
        # We'll use dot-product attention: score = Q * K^T / sqrt(d_k)
        # So no additional parameters. But we could have edge-type specific bias.
        # We'll stick with dot-product.

        self.dropout_layer = nn.Dropout(dropout)

    def forward(
        self,
        x_dict: Dict[str, torch.Tensor],
        edge_index_dict: Dict[Tuple[str, str, str], torch.Tensor],
        node_degrees: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Forward pass.

        Args:
            x_dict: Node features per type, shape [num_nodes_type, in_dim].
            edge_index_dict: Edge indices per edge type, shape [2, num_edges].
            node_degrees: Optional dict of node degrees per type, used for degree normalization.
                          Each tensor should have length equal to number of nodes of that type.

        Returns:
            out_dict: Updated node features per type, shape [num_nodes_type, out_dim].
        """
        # Step 1: Compute query, key, value for all nodes
        query_dict = {}
        key_dict = {}
        value_dict = {}  # will be computed per edge type later

        for node_type, x in x_dict.items():
            # Project to multi-head space
            q = self.lin_query[node_type](x)  # [N, heads * out_dim]
            k = self.lin_key[node_type](x)    # [N, heads * out_dim]
            # Reshape to separate heads: [N, heads, out_dim]
            out_dim = self.out_channels_dict.get(node_type, 64)
            query_dict[node_type] = q.view(-1, self.heads, out_dim)
            key_dict[node_type] = k.view(-1, self.heads, out_dim)

        # We'll compute values on the fly per edge type to save memory
        # But for degree normalization we need source degrees.

        # Prepare degree tensors if provided
        if self.degree_normalization and node_degrees is not None:
            # For each node type, compute degree normalization factor for each node
            # We'll use them during attention computation.
            deg_norm_dict = {}
            for node_type, deg in node_degrees.items():
                # deg: [num_nodes]
                # To avoid division by zero, add 1
                deg_sqrt = torch.sqrt(deg.float() + 1)
                deg_norm_dict[node_type] = deg_sqrt
        else:
            deg_norm_dict = None

        # Step 2: For each edge type, compute attention and propagate
        out_dict = {node_type: torch.zeros_like(x) for node_type, x in x_dict.items()}
        # Actually we need to accumulate contributions per node type.
        # We'll initialize outputs to zero.

        for edge_type_tuple, edge_index in edge_index_dict.items():
            src_type, rel_type, dst_type = edge_type_tuple

            # Get source and target features
            x_src = x_dict[src_type]   # [N_src, in_dim]
            x_dst = x_dict[dst_type]   # [N_dst, in_dim]

            # Number of nodes
            num_src = x_src.size(0)
            num_dst = x_dst.size(0)

            # Get queries for dst, keys for src
            query_dst = query_dict[dst_type]  # [N_dst, heads, out_dim_dst]
            key_src = key_dict[src_type]      # [N_src, heads, out_dim_src]

            # For dot-product attention, we need out_dim_src == out_dim_dst per head.
            # They may differ if out_channels_dict differs. We'll assume they are equal.
            # If not, we could project to common dimension. For simplicity, we assume they match.
            # Actually the blueprint says each node type may have different output dims.
            # In attention, we need to compare queries and keys of the same dimension.
            # So we require that for each edge type, src and dst output dims are equal.
            # We'll assert that.
            out_dim_src = self.out_channels_dict.get(src_type, 64)
            out_dim_dst = self.out_channels_dict.get(dst_type, 64)
            if out_dim_src != out_dim_dst:
                raise ValueError(
                    f"Attention requires same output dim for src and dst, "
                    f"got {out_dim_src} vs {out_dim_dst} for edge {edge_type_tuple}"
                )
            out_dim = out_dim_src

            # Extract source and target indices
            src_idx = edge_index[0]
            dst_idx = edge_index[1]

            # Gather queries and keys for these indices
            q_j = query_dst[dst_idx]  # [E, heads, out_dim]
            k_i = key_src[src_idx]    # [E, heads, out_dim]

            # Compute attention scores (dot product per head)
            # [E, heads] = sum over out_dim of q_j * k_i
            attn_logits = (q_j * k_i).sum(dim=-1)  # [E, heads]

            # Scale by sqrt(d_k)
            attn_logits = attn_logits / math.sqrt(out_dim)

            # Apply degree normalization if enabled
            if self.degree_normalization and deg_norm_dict is not None:
                # Get degree normalization factors for source and target nodes
                deg_src = deg_norm_dict[src_type][src_idx]  # [E]
                deg_dst = deg_norm_dict[dst_type][dst_idx]  # [E]
                # Normalization factor = 1 / sqrt(deg_src * deg_dst)
                norm_factor = 1.0 / (deg_src * deg_dst).clamp(min=1e-8)
                # Expand to heads dimension
                norm_factor = norm_factor.unsqueeze(-1)  # [E, 1]
                attn_logits = attn_logits * norm_factor

            # Softmax over incoming edges for each target node
            # Use pyg's softmax utility (does softmax over edges per target)
            attn_weights = softmax(attn_logits, dst_idx, num_nodes=num_dst)  # [E, heads]
            attn_weights = self.dropout_layer(attn_weights)

            # Compute value vectors for source nodes
            # Use edge-type specific value transformation if available
            if hasattr(self, 'lin_value') and f"{src_type}__{rel_type}__{dst_type}" in self.lin_value:
                value_linear = self.lin_value[f"{src_type}__{rel_type}__{dst_type}"]
            elif hasattr(self, 'lin_value') and src_type in self.lin_value:
                # Fallback to source-type specific
                value_linear = self.lin_value[src_type]
            else:
                # Last resort: use same as key? Not good. Raise error.
                raise ValueError(f"No value linear for edge {edge_type_tuple}")

            # Project source features to value space
            v_src = value_linear(x_src)  # [N_src, heads * out_dim]
            v_src = v_src.view(-1, self.heads, out_dim)  # [N_src, heads, out_dim]

            # Gather values for source indices
            v_i = v_src[src_idx]  # [E, heads, out_dim]

            # Weighted sum: for each target, sum over incoming edges of attn * value
            # This is a message passing operation.
            # We'll use scatter_add to accumulate.
            # Shape: [num_dst, heads, out_dim]
            out_dst = torch.zeros(num_dst, self.heads, out_dim, device=x_src.device)
            out_dst.index_add_(0, dst_idx, attn_weights.unsqueeze(-1) * v_i)  # [E, heads, out_dim] broadcast

            # Reshape output: [num_dst, heads * out_dim] or [num_dst, out_dim] if concat=False
            if self.concat:
                out_dst = out_dst.view(num_dst, self.heads * out_dim)
            else:
                out_dst = out_dst.mean(dim=1)  # average over heads

            # Add to output dict for this node type
            if dst_type in out_dict:
                out_dict[dst_type] = out_dict[dst_type] + out_dst
            else:
                out_dict[dst_type] = out_dst

        # Apply residual connection? Not included here; caller can do that.

        return out_dict

    def __repr__(self):
        return f"{self.__class__.__name__}(heads={self.heads}, concat={self.concat})"


# ------------------------------------------------------------------------------
# HeteroGraphSAGE (simpler alternative, not used in v7 but kept for reference)
# ------------------------------------------------------------------------------

class HeteroSAGEConv(MessagePassing):
    """
    Heterogeneous GraphSAGE convolution (mean aggregator).
    Not used in final v7 model but provided for ablation studies.
    """
    def __init__(self, in_channels_dict: Dict[str, int], out_channels: int, edge_types: List[Tuple]):
        super().__init__(aggr='mean')
        self.in_channels_dict = in_channels_dict
        self.out_channels = out_channels
        self.edge_types = edge_types
        # Linear per node type
        self.lin = nn.ModuleDict({
            node_type: nn.Linear(in_dim, out_channels, bias=False)
            for node_type, in_dim in in_channels_dict.items()
        })

    def forward(self, x_dict, edge_index_dict):
        out_dict = {}
        for node_type, x in x_dict.items():
            out_dict[node_type] = self.lin[node_type](x)
        # For each edge type, propagate
        for edge_type, edge_index in edge_index_dict.items():
            src_type, rel, dst_type = edge_type
            x_src = out_dict[src_type]
            x_dst = out_dict[dst_type]
            # Message passing from src to dst
            out = self.propagate(edge_index, x=(x_src, x_dst))
            out_dict[dst_type] = out_dict[dst_type] + out
        return out_dict

    def message(self, x_j):
        return x_j

# ------------------------------------------------------------------------------
# End of file
# ------------------------------------------------------------------------------