"""Positional encodings.

``SinusoidalPE`` builds the fixed formula once, stores it as a non-trainable
buffer and adds it to the embeddings.  ``NoPE`` adds nothing and exists so the
"no positional encoding" experiment is a config change, not a code change.
"""

from __future__ import annotations

import math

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


class SinusoidalPE(nn.Module):
    """Fixed sinusoidal position encoding added to the embeddings.

    ``PE[pos, 2i] = sin(pos / 10000 ** (2i / d_model))``
    ``PE[pos, 2i+1] = cos(pos / 10000 ** (2i / d_model))``
    """

    def __init__(self, d_model: int, max_len: int = 512) -> None:
        super().__init__()
        self.d_model = d_model
        self.max_len = max_len
        self.register_buffer("pe", _sinusoidal_table(max_len, d_model), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        if seq_len > self.max_len:
            raise ValueError(
                f"sequence length {seq_len} exceeds max_len {self.max_len}"
            )
        pe = self.pe[:seq_len].to(dtype=x.dtype, device=x.device)
        return x + pe.unsqueeze(0)


def _sinusoidal_table(max_len: int, d_model: int) -> torch.Tensor:
    if d_model % 2 != 0:
        raise ValueError(f"d_model must be even for sinusoidal PE, got {d_model}")
    position = torch.arange(max_len, dtype=torch.float32).unsqueeze(1)
    div_term = torch.exp(
        torch.arange(0, d_model, 2, dtype=torch.float32)
        * (-math.log(10000.0) / d_model)
    )
    pe = torch.zeros(max_len, d_model, dtype=torch.float32)
    pe[:, 0::2] = torch.sin(position * div_term)
    pe[:, 1::2] = torch.cos(position * div_term)
    return pe
