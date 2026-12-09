"""Attention masks.

One convention is used everywhere in this repo:

    True  = the query may attend to that key
    False = the key is blocked

Masks are built as boolean tensors and converted to an additive bias only when
they meet the attention scores.  ``apply_mask`` in ``layers/attention.py``
performs that conversion.
"""

from __future__ import annotations

import torch


def make_padding_mask(ids: torch.Tensor, pad_id: int = 0) -> torch.Tensor:
    """Return ``(batch, seq)`` True for real tokens and False for ``<PAD>``."""
    return ids.ne(pad_id)


def make_causal_mask(length: int, device: torch.device | None = None) -> torch.Tensor:
    """Return ``(length, length)`` True where position ``j`` may be seen by ``i``.

    The diagonal is allowed (a token sees itself) and the strict upper triangle
    is blocked (a token never sees a future token).
    """
    return torch.tril(torch.ones(length, length, dtype=torch.bool, device=device))


def combine_masks(*masks: torch.Tensor) -> torch.Tensor:
    """AND masks together, broadcasting ``(batch, key_len)`` against ``(q, k)``.

    ``make_padding_mask`` describes keys, so a ``(batch, key_len)`` mask is
    reshaped to ``(batch, 1, 1, key_len)`` before the logical AND.
    """
    if not masks:
        raise ValueError("combine_masks needs at least one mask")

    result = _broadcast_mask(masks[0])
    for mask in masks[1:]:
        result = result & _broadcast_mask(mask)
    return result


def make_decoder_mask(
    target_ids: torch.Tensor,
    pad_id: int = 0,
    causal: bool = True,
) -> torch.Tensor:
    """Return ``(batch, tgt_len, tgt_len)`` mask for decoder self-attention.

    Padding keys are always blocked (no batch element sees its own ``<PAD>``),
    and, when ``causal`` is true, future keys are blocked as well.
    """
    padding = make_padding_mask(target_ids, pad_id).unsqueeze(1)  # (batch, 1, tgt)
    if not causal:
        return padding

    tgt_len = target_ids.size(1)
    causal_mask = make_causal_mask(tgt_len, device=target_ids.device)  # (tgt, tgt)
    return padding.to(target_ids.device) & causal_mask.unsqueeze(0)


def _broadcast_mask(mask: torch.Tensor) -> torch.Tensor:
    """Reshape a mask so it lines up with ``(batch, heads, q_len, k_len)`` scores."""
    if mask.dim() == 2:
        # Either a causal (q_len, k_len) mask or a padding (batch, key_len) mask.
        if mask.size(0) == mask.size(1):
            return mask.view(1, 1, mask.size(0), mask.size(1))
        return mask.view(mask.size(0), 1, 1, mask.size(1))
    if mask.dim() == 3:
        return mask.unsqueeze(1)
    if mask.dim() == 4:
        return mask
    raise ValueError(f"unsupported mask rank {mask.dim()}; expected 2, 3 or 4")
