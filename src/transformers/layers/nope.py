"""Positional encoding that adds nothing.

``NoPE`` exists so the "no positional encoding" experiment is a config change,
not a code change.
"""

from __future__ import annotations

import torch
from torch import nn


class NoPE(nn.Module):
    """Adds no positional information."""

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x
