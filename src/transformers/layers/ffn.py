"""Position-wise feed-forward network: Linear, ReLU, Linear."""

from __future__ import annotations

from torch import nn


class FFN(nn.Module):
    """Two linear layers with a ReLU between them, applied at each position."""

    def __init__(self, d_model: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.linear1 = nn.Linear(d_model, d_ff)
        self.linear2 = nn.Linear(d_ff, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.linear2(self.dropout(self.linear1(x).relu()))
