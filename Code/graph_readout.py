"""Graph-level readout inside the single CPP neural network."""
import torch
from torch import nn


class GraphReadout(nn.Module):
    def __init__(self, width, output_width=32):
        super().__init__()
        self.output_width = output_width
        self.projection = nn.Sequential(nn.Linear(3 * width + 1, output_width),
                                        nn.LayerNorm(output_width), nn.GELU())

    def forward(self, nodes, valid, lengths):
        lengths = lengths.to(nodes.dtype).unsqueeze(-1)
        total = nodes.masked_fill(~valid.unsqueeze(-1), 0.).sum(1)
        mean = total / lengths
        maximum = nodes.masked_fill(~valid.unsqueeze(-1), -torch.inf).max(1).values
        cardinality = total / lengths.sqrt()
        features = torch.cat((mean, maximum, cardinality, lengths.log1p() / 4.), -1)
        return self.projection(features)
