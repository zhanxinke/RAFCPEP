"""Sequence-local and frozen-ESM semantic edges within one peptide.

Semantic similarity is an input relation, not a predicted spatial contact.
No labels, other peptides, or fitted dataset statistics enter construction.
"""
from __future__ import annotations

import math

import torch
from torch.nn import functional as F


HYDROPATHY = {
    "A": 1.8, "R": -4.5, "N": -3.5, "D": -3.5, "C": 2.5,
    "Q": -3.5, "E": -3.5, "G": -0.4, "H": -3.2, "I": 4.5,
    "L": 3.8, "K": -3.9, "M": 1.9, "F": 2.8, "P": -1.6,
    "S": -0.8, "T": -0.7, "W": -0.9, "Y": -1.3, "V": 4.2,
}
SIDECHAIN_PKA = {"D": 3.90, "E": 4.07, "H": 6.04, "C": 8.37,
                 "Y": 10.46, "K": 10.54, "R": 12.48}
EDGE_FIELDS = ("signed_sequence_offset", "log_sequence_distance", "backbone",
               "window_skip", "semantic", "sidechain_charge_product",
               "absolute_hydropathy_difference", "hydropathy_product")
EDGE_DIMS = {"none": 0, "position": 5, "physchem": len(EDGE_FIELDS)}


def sidechain_charge(amino, ph=7.4):
    if amino not in SIDECHAIN_PKA:
        return 0.
    pka = SIDECHAIN_PKA[amino]
    if amino in "DECY":
        return -1. / (1. + 10. ** (pka - ph))
    return 1. / (1. + 10. ** (ph - pka))


def build_residue_edges(sequence, window=1, knn=0, bidirectional=False,
                        features="none", embeddings=None):
    if not sequence or not set(sequence) <= HYDROPATHY.keys():
        raise ValueError("Expected a nonempty canonical peptide")
    if window < 1 or knn < 0 or features not in EDGE_DIMS:
        raise ValueError("Invalid residue graph configuration")
    length = len(sequence)
    # Keep the legacy ordering for the default chain graph.
    local = [(i, i + offset) for offset in range(1, window + 1)
             for i in range(length - offset)]
    edges = local + [(j, i) for i, j in local] if bidirectional else local
    semantic = set()
    if knn:
        if embeddings is None or embeddings.ndim != 2 or len(embeddings) != length:
            raise ValueError("Semantic residue edges require aligned frozen ESM features")
        if not torch.isfinite(embeddings).all():
            raise ValueError("Nonfinite ESM features in residue graph")
        vectors = F.normalize(embeddings.detach().float().cpu(), dim=-1)
        similarity = vectors @ vectors.T
        positions = torch.arange(length)
        available = (positions[:, None] - positions[None, :]).abs() > window
        # Stable sorting makes ties resolve by residue index.
        ranked = similarity.masked_fill(~available, -torch.inf).argsort(dim=1, descending=True, stable=True)
        for i in range(length):
            candidates = ranked[i][available[i, ranked[i]]][:knn]
            for j in candidates.tolist():
                # A selected neighbor sends its message to the query residue.
                semantic.add((j, i))
                if bidirectional:
                    semantic.add((i, j))
        edges += sorted(semantic)
    edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).T.contiguous()
    dimension = EDGE_DIMS[features]
    attributes = torch.empty((len(edges), dimension), dtype=torch.float32)
    if dimension:
        hydro = [HYDROPATHY[aa] / 4.5 for aa in sequence]
        charges = [sidechain_charge(aa) for aa in sequence]
        for row, (i, j) in enumerate(edges):
            distance = abs(j - i)
            values = [(j - i) / max(length - 1, 1),
                      math.log1p(distance) / math.log1p(max(length - 1, 1)),
                      float(distance == 1), float(1 < distance <= window),
                      float((i, j) in semantic), charges[i] * charges[j],
                      abs(hydro[i] - hydro[j]), hydro[i] * hydro[j]]
            attributes[row] = torch.tensor(values[:dimension])
    return edge_index, attributes
