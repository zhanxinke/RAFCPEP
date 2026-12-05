from __future__ import annotations

import torch
from torch import nn
from torch.nn.utils.rnn import pad_sequence
from torch_geometric.nn import ARMAConv, GATConv, GATv2Conv, GCNConv, GINConv, GINEConv, NNConv, SAGEConv, TransformerConv
from graph_readout import GraphReadout


MODES = ("esm", "graph", "concat", "local_mean", "global_attention", "local_attention")


class GraphEncoder(nn.Module):
    """Trainable atom-to-residue encoder for the PepMNet input features."""

    def __init__(self, atom_dim: int, bond_dim: int, residue_dim: int, width: int,
                 residue_stats=None, stacks: int = 2, layers: int = 2, residual: bool = False,
                 graph_type: str = "arma", atom_pooling: str = "sum", heads: int = 4, dropout: float = 0.,
                 residue_edge_dim: int = 0, atom_width: int = 16, esm_dim: int = 0, graph_esm_width: int = 0):
        super().__init__()
        if graph_type not in {"arma", "gat", "gat_edge", "gatv2", "gatv2_edge", "transformer_edge", "sage", "gcn", "gin", "gine"} or atom_pooling not in {"sum", "mean", "mean_count"}:
            raise ValueError("Invalid graph encoder or atom pooling")
        if graph_type in {"gat", "gat_edge", "gatv2", "gatv2_edge", "transformer_edge"} and width % heads:
            raise ValueError("Graph width must divide into attention heads")
        if atom_width < 1 or min(graph_esm_width, residue_edge_dim) < 0:
            raise ValueError("Invalid graph feature dimensions")
        self.edge_aware = graph_type in {"gine", "gat_edge", "gatv2_edge", "transformer_edge"}
        if residue_edge_dim and not self.edge_aware:
            raise ValueError("Selected residue convolution does not use explicit edge features")
        self.graph_type, self.atom_pooling, self.residual = graph_type, atom_pooling, residual
        self.residue_edge_dim = residue_edge_dim
        self.graph_esm_projection = (nn.Sequential(nn.LayerNorm(esm_dim), nn.Linear(esm_dim, graph_esm_width), nn.GELU())
                                     if graph_esm_width else None)
        input_width = atom_width + residue_dim + graph_esm_width + int(atom_pooling == "mean_count")
        self.atom_conv1 = NNConv(
            atom_dim, atom_width, nn.Linear(bond_dim, atom_dim * atom_width)
        )
        self.atom_conv2 = NNConv(
            atom_width, atom_width, nn.Linear(bond_dim, atom_width * atom_width)
        )
        if graph_type == "arma":
            self.residue_conv = ARMAConv(input_width, width, num_stacks=stacks, num_layers=layers)
        else:
            self.residue_projection = nn.Linear(input_width, width)
            self.residue_edge_encoder = nn.Linear(residue_edge_dim, width) if residue_edge_dim else None
            self.residue_convs = nn.ModuleList()
            self.residue_norms = nn.ModuleList()
            self.residue_dropout = nn.Dropout(dropout)
            for _ in range(layers):
                if graph_type == "gatv2":
                    convolution = GATv2Conv(width, width // heads, heads=heads, dropout=dropout)
                elif graph_type in {"gat", "gat_edge", "gatv2_edge"}:
                    cls = GATv2Conv if graph_type == "gatv2_edge" else GATConv
                    convolution = cls(width, width // heads, heads=heads, dropout=dropout,
                                      edge_dim=width if residue_edge_dim else None, fill_value=0.)
                elif graph_type == "transformer_edge":
                    convolution = TransformerConv(width, width // heads, heads=heads, dropout=dropout,
                                                  edge_dim=width if residue_edge_dim else None, beta=True)
                elif graph_type == "sage":
                    convolution = SAGEConv(width, width)
                elif graph_type == "gin":
                    convolution = GINConv(nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)), train_eps=True)
                elif graph_type == "gine":
                    convolution = GINEConv(nn.Sequential(nn.Linear(width, width), nn.GELU(), nn.Linear(width, width)),
                                           train_eps=True)
                else:
                    convolution = GCNConv(width, width)
                self.residue_convs.append(convolution)
                self.residue_norms.append(nn.LayerNorm(width))
        self.normalize_residues = residue_stats is not None
        if self.normalize_residues:
            mean = torch.tensor(residue_stats["mean"], dtype=torch.float32)
            scale = torch.tensor(residue_stats["std"], dtype=torch.float32)
            if mean.shape != (residue_dim,) or scale.shape != (residue_dim,):
                raise ValueError("Residue normalization dimensions do not match graph features")
            if not torch.isfinite(mean).all() or not torch.isfinite(scale).all() or (scale <= 0).any():
                raise ValueError("Residue normalization requires finite statistics and positive scales")
            self.register_buffer("residue_mean", mean)
            self.register_buffer("residue_scale", scale)
        self.residue_skip = nn.Linear(input_width, width) if residual else None
        self.output_norm = nn.LayerNorm(width)

    def forward(self, graph, lengths, embeddings=None):
        atoms = self.atom_conv1(graph.x, graph.edge_index, graph.edge_attr).relu()
        atoms = self.atom_conv2(atoms, graph.edge_index, graph.edge_attr).relu()
        residue_sums = atoms.new_zeros(graph.residue_features.size(0), atoms.size(-1))
        residue_sums.index_add_(0, graph.atom_to_residue, atoms)
        if self.atom_pooling in {"mean", "mean_count"}:
            counts = torch.bincount(graph.atom_to_residue, minlength=len(residue_sums)).to(atoms.dtype).clamp_min(1)
            residue_sums = residue_sums / counts[:, None]
            if self.atom_pooling == "mean_count":
                residue_sums = torch.cat((residue_sums, counts.log1p()[:, None]), dim=-1)
        attributes = graph.residue_features
        if self.normalize_residues:
            attributes = (attributes - self.residue_mean) / self.residue_scale
        inputs = torch.cat((residue_sums, attributes), dim=-1)
        if self.graph_esm_projection is not None:
            if embeddings is None:
                raise ValueError("Early ESM graph features require aligned sequence embeddings")
            aligned = torch.cat([embeddings[row, :length] for row, length in enumerate(lengths)], dim=0)
            inputs = torch.cat((inputs, self.graph_esm_projection(aligned)), dim=-1)
        if self.graph_type == "arma":
            residues = self.residue_conv(inputs, graph.residue_edge_index).relu()
        else:
            residues = self.residue_projection(inputs)
            edge_attributes = None
            if self.edge_aware:
                if self.residue_edge_dim:
                    if graph.residue_edge_attr.shape != (graph.residue_edge_index.size(1), self.residue_edge_dim):
                        raise ValueError("Residue edge features do not align with residue edges")
                    edge_attributes = self.residue_edge_encoder(graph.residue_edge_attr)
                else:
                    edge_attributes = residues.new_zeros((graph.residue_edge_index.size(1), residues.size(-1)))
            for convolution, normalization in zip(self.residue_convs, self.residue_norms):
                messages = (convolution(residues, graph.residue_edge_index, edge_attributes)
                            if self.edge_aware else convolution(residues, graph.residue_edge_index))
                delta = self.residue_dropout(messages.relu())
                residues = normalization(residues + delta if self.residual else delta)
        if self.residue_skip is not None:
            residues = residues + self.residue_skip(inputs)
        residues = self.output_norm(residues)
        return pad_sequence(residues.split(lengths), batch_first=True)


class CrossFusion(nn.Module):
    def __init__(self, width: int, heads: int, mode: str, radius: int,
                 attention_dropout: float = 0., qk_normalization: bool = False):
        super().__init__()
        if width < 1 or heads < 1 or width % heads or not 0 <= attention_dropout < 1:
            raise ValueError("Invalid cross-attention width, heads, or dropout")
        if qk_normalization and mode == "local_mean":
            raise ValueError("Q/K normalization requires attention queries and keys")
        self.mode = mode
        self.radius = radius
        self.heads = heads
        self.head_dim = width // heads
        self.value = nn.Linear(width, width)
        self.output = nn.Linear(width, width)
        if mode != "local_mean":
            self.query = nn.Linear(width, width)
            self.key = nn.Linear(width, width)
        self.attention_dropout = nn.Dropout(attention_dropout)
        self.logit_scale = (nn.Parameter(torch.full((heads, 1, 1), float(torch.tensor(10.).log())))
                            if qk_normalization else None)

    def forward(self, sequence, graph, valid):
        available = valid[:, None, :]
        if self.mode != "global_attention":
            positions = torch.arange(sequence.size(1), device=sequence.device)
            nearby = (positions[:, None] - positions[None, :]).abs() <= self.radius
            # Give padded queries a nonempty row. Pooling discards their outputs.
            available = available & (nearby | ~valid[:, :, None])

        values = self.value(graph)
        if self.mode == "local_mean":
            weights = available.to(values.dtype)
            weights = weights / weights.sum(dim=-1, keepdim=True)
            return self.output(self.attention_dropout(weights) @ values)

        batch_size, length, _ = sequence.shape
        head_shape = (batch_size, length, self.heads, self.head_dim)
        query = self.query(sequence).reshape(head_shape).transpose(1, 2)
        key = self.key(graph).reshape(head_shape).transpose(1, 2)
        value = values.reshape(head_shape).transpose(1, 2)
        if self.logit_scale is not None:
            query = nn.functional.normalize(query, dim=-1)
            key = nn.functional.normalize(key, dim=-1)
            scores = (query @ key.transpose(-1, -2)) * self.logit_scale.exp().clamp(max=100)
        else:
            scores = query @ key.transpose(-1, -2) / self.head_dim**0.5
        weights = scores.masked_fill(~available[:, None], float("-inf")).softmax(dim=-1)
        weights = self.attention_dropout(weights)
        mixed = (weights @ value).transpose(1, 2).reshape(batch_size, length, -1)
        return self.output(mixed)


class CPPClassifier(nn.Module):
    def __init__(
        self, mode: str, esm_dim: int, graph_dims: tuple[int, int, int],
        width: int, heads: int, radius: int, dropout: float, pooling: str = "mean",
        residue_stats=None, graph_stacks: int = 2, graph_layers: int = 2,
        graph_residual: bool = False, fusion_gate: bool = False, raw_esm_skip: bool = False,
        graph_type: str = "arma", atom_pooling: str = "sum", graph_heads: int = 4,
        graph_readout: bool = False,
        residue_edge_dim: int = 0, atom_width: int = 16, graph_esm_width: int = 0,
        adaptive_fusion_gate: bool = False,
        bidirectional_cross_attention: bool = False,
        bidirectional_merge: str = "project", cross_share_projections: bool = False,
        cross_pre_norm: bool = False, attention_dropout: float = 0.,
        qk_normalization: bool = False,
        classifier_width: int = 0, raw_readout_width: int = 0,
        graph_readout_width: int = 32, classifier_dropout: float | None = None,
    ):
        super().__init__()
        self.mode = mode
        if min(classifier_width, raw_readout_width) < 0 or graph_readout_width < 1:
            raise ValueError('Invalid readout dimensions')
        if classifier_dropout is not None and not 0 <= classifier_dropout < 1:
            raise ValueError('Invalid classifier dropout')
        head_width = classifier_width or width
        raw_width = raw_readout_width or width
        head_dropout = dropout if classifier_dropout is None else classifier_dropout
        if adaptive_fusion_gate and mode in {"esm", "graph"}:
            raise ValueError("Adaptive fusion requires both branches")
        if graph_esm_width and mode in {"esm", "graph"}:
            raise ValueError("Early ESM graph features require both branches")
        if bidirectional_cross_attention and mode not in {"local_attention", "global_attention"}:
            raise ValueError("Bidirectional cross attention requires an attention fusion mode")
        if bidirectional_merge not in {"project", "mean", "gated", "concat"}:
            raise ValueError("Invalid bidirectional merge")
        if not bidirectional_cross_attention and (bidirectional_merge != "project" or cross_share_projections):
            raise ValueError("Reciprocal merge and shared projections require bidirectional cross attention")
        if (cross_pre_norm or attention_dropout or qk_normalization) and mode not in {"local_attention", "global_attention"}:
            raise ValueError("Cross-attention normalization and dropout require attention fusion")
        self.bidirectional_merge = bidirectional_merge
        if pooling not in {"mean", "mean_max", "attention"}:
            raise ValueError("Pooling must be mean, mean_max or attention")
        self.pooling = pooling
        self.gate = nn.Parameter(torch.tensor(-2.0)) if fusion_gate and not adaptive_fusion_gate and mode not in {"esm", "graph"} else None
        if mode != "graph":
            self.sequence_projection = nn.Sequential(nn.Linear(esm_dim, width), nn.LayerNorm(width))
        if mode != "esm":
            self.graph_encoder = GraphEncoder(*graph_dims, width, residue_stats=residue_stats,
                                              stacks=graph_stacks, layers=graph_layers, residual=graph_residual,
                                              graph_type=graph_type, atom_pooling=atom_pooling, heads=graph_heads, dropout=dropout,
                                              residue_edge_dim=residue_edge_dim, atom_width=atom_width,
                                              esm_dim=esm_dim, graph_esm_width=graph_esm_width)
        if mode == "concat":
            self.fusion = nn.Sequential(nn.Linear(2 * width, width), nn.GELU())
        if mode in {"local_mean", "global_attention", "local_attention"}:
            self.fusion = CrossFusion(width, heads, mode, radius, attention_dropout, qk_normalization)
        self.fusion_dropout = nn.Dropout(dropout)
        self.raw_sequence_projection = (
            nn.Sequential(nn.LayerNorm(2 * esm_dim), nn.Linear(2 * esm_dim, raw_width), nn.GELU())
            if raw_esm_skip and mode != "graph" else None
        )
        if graph_readout and mode == "esm":
            raise ValueError("Graph readout requires the graph branch")
        self.graph_readout = GraphReadout(width, output_width=graph_readout_width) if graph_readout else None
        fused_width = width * (2 if bidirectional_cross_attention and bidirectional_merge == "concat" else 1)
        pooled_width = fused_width * (2 if pooling == "mean_max" else 1)
        if pooling == "attention":
            self.pool_attention = nn.Linear(fused_width, 1)
        if self.raw_sequence_projection is not None:
            pooled_width += raw_width
        if self.graph_readout is not None:
            pooled_width += self.graph_readout.output_width
        self.classifier = nn.Sequential(
            nn.LayerNorm(pooled_width), nn.Linear(pooled_width, head_width), nn.GELU(),
            nn.Dropout(head_dropout), nn.Linear(head_width, 1),
        )
        # Construct after existing modules to preserve their initialization order.
        self.adaptive_gate = nn.Linear(2 * width, 1) if adaptive_fusion_gate else None
        if self.adaptive_gate is not None:
            nn.init.zeros_(self.adaptive_gate.weight)
            nn.init.constant_(self.adaptive_gate.bias, -2.)
        # Append optional modules so old models retain their exact initialization and state keys.
        self.reverse_fusion = ((self.fusion if cross_share_projections
                               else CrossFusion(width, heads, mode, radius, attention_dropout, qk_normalization))
                               if bidirectional_cross_attention else None)
        self.reverse_gate = (nn.Parameter(torch.tensor(-2.0))
                             if bidirectional_cross_attention and self.gate is not None else None)
        self.reverse_adaptive_gate = (nn.Linear(2 * width, 1)
                                      if bidirectional_cross_attention and adaptive_fusion_gate else None)
        if self.reverse_adaptive_gate is not None:
            nn.init.zeros_(self.reverse_adaptive_gate.weight)
            nn.init.constant_(self.reverse_adaptive_gate.bias, -2.)
        self.bidirectional_projection = (nn.Sequential(nn.Linear(2 * width, width), nn.GELU(), nn.LayerNorm(width))
                                         if bidirectional_cross_attention and bidirectional_merge == "project" else None)
        self.merge_gate = nn.Linear(2 * width, 1) if bidirectional_cross_attention and bidirectional_merge == "gated" else None
        if self.merge_gate is not None:
            nn.init.zeros_(self.merge_gate.weight)
            nn.init.zeros_(self.merge_gate.bias)
        self.cross_sequence_norm = nn.LayerNorm(width) if cross_pre_norm else None
        self.cross_graph_norm = nn.LayerNorm(width) if cross_pre_norm else None

    def forward(self, embeddings, graph, lengths):
        sequence = self.sequence_projection(embeddings) if self.mode != "graph" else None
        graph_features = self.graph_encoder(graph, lengths, embeddings) if self.mode != "esm" else None
        reference = sequence if sequence is not None else graph_features
        lengths_tensor = torch.as_tensor(lengths, device=reference.device)
        positions = torch.arange(reference.size(1), device=reference.device)
        valid = positions < lengths_tensor[:, None]
        gate = (self.adaptive_gate(torch.cat((sequence, graph_features), dim=-1)).sigmoid()
                if self.adaptive_gate is not None else self.gate.sigmoid() if self.gate is not None else None)

        features = reference
        if self.mode == "concat":
            delta = self.fusion(torch.cat((sequence, graph_features), dim=-1))
            features = sequence + self.fusion_dropout(delta * gate if gate is not None else delta)
        elif self.mode in {"local_mean", "global_attention", "local_attention"}:
            query_sequence = self.cross_sequence_norm(sequence) if self.cross_sequence_norm is not None else sequence
            query_graph = self.cross_graph_norm(graph_features) if self.cross_graph_norm is not None else graph_features
            delta = self.fusion(query_sequence, query_graph, valid)
            features = sequence + self.fusion_dropout(delta * gate if gate is not None else delta)
            if self.reverse_fusion is not None:
                # Both directions read the original branch features, in parallel.
                reverse_delta = self.reverse_fusion(query_graph, query_sequence, valid)
                reverse_gate = (self.reverse_adaptive_gate(torch.cat((graph_features, sequence), dim=-1)).sigmoid()
                                if self.reverse_adaptive_gate is not None
                                else self.reverse_gate.sigmoid() if self.reverse_gate is not None else None)
                reverse_features = graph_features + self.fusion_dropout(
                    reverse_delta * reverse_gate if reverse_gate is not None else reverse_delta)
                if self.bidirectional_merge == "project":
                    features = self.bidirectional_projection(torch.cat((features, reverse_features), dim=-1))
                elif self.bidirectional_merge == "mean":
                    features = .5 * (features + reverse_features)
                elif self.bidirectional_merge == "gated":
                    balance = self.merge_gate(torch.cat((features, reverse_features), dim=-1)).sigmoid()
                    features = balance * features + (1 - balance) * reverse_features
                else:
                    features = torch.cat((features, reverse_features), dim=-1)

        pooled = features.masked_fill(~valid.unsqueeze(-1), 0).sum(dim=1)
        pooled = pooled / lengths_tensor.unsqueeze(-1)
        if self.pooling == "attention":
            weights = self.pool_attention(features).squeeze(-1).masked_fill(~valid, float("-inf")).softmax(-1)
            pooled = (features * weights.unsqueeze(-1)).sum(1)
        if self.pooling == "mean_max":
            maximum = features.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(dim=1).values
            pooled = torch.cat((pooled, maximum), dim=-1)
        if self.raw_sequence_projection is not None:
            raw_mean = embeddings.masked_fill(~valid.unsqueeze(-1), 0).sum(1) / lengths_tensor.unsqueeze(-1)
            raw_max = embeddings.masked_fill(~valid.unsqueeze(-1), float("-inf")).max(1).values
            pooled = torch.cat((pooled, self.raw_sequence_projection(torch.cat((raw_mean, raw_max), -1))), -1)
        if self.graph_readout is not None:
            pooled = torch.cat((pooled, self.graph_readout(graph_features, valid, lengths_tensor)), -1)
        return self.classifier(pooled).squeeze(-1)
