"""Scaled dot-product attention, broken into small steps.

The step helpers (``attention_scores``, ``apply_mask``) are the same functions
the notebook demonstrates, so the demo and the real model cannot drift apart.
Masks are boolean with ``True = may attend``.
"""

from __future__ import annotations

import math

import torch
from torch import nn


def attention_scores(q: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """Return ``q @ k.T`` over the last dimension.

    Works with plain ``(..., q_len, d_k)`` / ``(..., k_len, d_k)`` tensors and
    with ``(batch, heads, seq, d_k)`` tensors, which is what the model uses.
    """
    return q @ k.transpose(-2, -1)


def apply_mask(
    scores: torch.Tensor,
    mask: torch.Tensor | None,
    mask_value: float = -1e9,
) -> torch.Tensor:
    """Set blocked positions of ``scores`` to ``mask_value``.

    ``mask`` is boolean with ``True = may attend``.  It may be
    ``(batch, key_len)``, ``(q_len, k_len)``, ``(batch, q_len, k_len)`` or the
    full ``(batch, heads, q_len, k_len)``.  Additive float masks are accepted
    too and added directly.
    """
    if mask is None:
        return scores
    if not mask.dtype.is_floating_point:
        mask = _align_mask(mask, scores)
        return scores.masked_fill(~mask, mask_value)
    return scores + mask.to(dtype=scores.dtype, device=scores.device)


def scaled_dot_product_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    mask: torch.Tensor | None = None,
    return_weights: bool = False,
):
    """Softmax over ``scores / sqrt(d_k)`` and a weighted sum of ``v``.

    Returns the output, or ``(output, weights)`` when ``return_weights``.
    Dropout is applied by ``MultiHeadAttention`` so this step stays pure.
    """
    d_k = q.size(-1)
    scores = attention_scores(q, k) / math.sqrt(d_k)
    scores = apply_mask(scores, mask)
    weights = torch.softmax(scores, dim=-1)
    output = weights @ v
    if return_weights:
        return output, weights
    return output


class MultiHeadAttention(nn.Module):
    """Multi-head scaled dot-product attention written by hand.

    Inputs are ``(batch, q_len, d_model)`` and ``(batch, k_len, d_model)``.
    Internally they are split into ``(batch, heads, seq, d_k)`` with
    ``d_k = d_model / heads``, attended, merged back and passed through the
    output projection.
    """

    def __init__(self, d_model: int, n_heads: int, dropout: float = 0.0) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")
        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.q_proj = nn.Linear(d_model, d_model)
        self.k_proj = nn.Linear(d_model, d_model)
        self.v_proj = nn.Linear(d_model, d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        mask: torch.Tensor | None = None,
        return_weights: bool = False,
    ):
        batch, q_len, _ = query.shape
        k_len = key.size(1)

        q = self._split(self.q_proj(query), batch, q_len)  # (B, H, q, d_k)
        k = self._split(self.k_proj(key), batch, k_len)
        v = self._split(self.v_proj(value), batch, k_len)

        output, weights = scaled_dot_product_attention(
            q, k, v, mask, return_weights=True
        )
        output = self.dropout(output)
        output = output.transpose(1, 2).contiguous().view(batch, q_len, self.d_model)
        output = self.out_proj(output)
        if return_weights:
            return output, weights
        return output

    def _split(self, x: torch.Tensor, batch: int, seq_len: int) -> torch.Tensor:
        return x.view(batch, seq_len, self.n_heads, self.d_k).transpose(1, 2)


def _align_mask(mask: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Broadcast a compact boolean mask to the ``scores`` shape."""
    if mask.dim() == 2:
        if mask.size(0) == mask.size(1):
            mask = mask.view(1, 1, mask.size(0), mask.size(1))
        else:
            mask = mask.view(mask.size(0), 1, 1, mask.size(1))
    elif mask.dim() == 3:
        mask = mask.unsqueeze(1)
    elif mask.dim() != 4:
        raise ValueError(f"unsupported mask rank {mask.dim()}; expected 2, 3 or 4")
    return mask.expand_as(scores)
