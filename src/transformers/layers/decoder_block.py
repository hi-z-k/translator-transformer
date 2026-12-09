"""Post-norm decoder block."""

from __future__ import annotations

import torch
from torch import nn

from transformers.layers.attention import MultiHeadAttention
from transformers.layers.ffn import FFN
from transformers.masks import make_causal_mask


class DecoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        use_cross_attention: bool = True,
        use_causal_mask: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.use_cross_attention = use_cross_attention
        self.use_causal_mask = use_causal_mask
        self.use_residual = use_residual

    def forward(
        self,
        x,
        memory,
        self_mask=None,
        cross_mask=None,
        return_attention: bool = False,
    ):
        # ``self_mask`` is the padding mask for the decoder target keys and is
        # ``None`` when padding is not masked.  The causal restriction is applied
        # on top of it when the model keeps the causal mask enabled.
        attn_mask = self_mask
        if self.use_causal_mask:
            causal = make_causal_mask(x.size(1), device=x.device)  # (q_len, k_len)
            if attn_mask is None:
                attn_mask = causal
            else:
                attn_mask = attn_mask & causal.unsqueeze(0)
        attended, self_weights = self.self_attention(
            x, x, x, attn_mask, return_weights=True
        )
        attn_out = self.dropout(attended)
        x = self.norm1(x + attn_out if self.use_residual else attn_out)

        if self.use_cross_attention:
            attended, cross_weights = self.cross_attention(
                x, memory, memory, cross_mask, return_weights=True
            )
            cross_out = self.dropout(attended)
            x = self.norm2(x + cross_out if self.use_residual else cross_out)
        else:
            # No cross attention: keep a zero weight tensor of the usual shape so
            # attention bookkeeping and plotting stay well formed.
            cross_weights = torch.zeros(
                x.size(0),
                self.self_attention.n_heads,
                x.size(1),
                memory.size(1),
                device=x.device,
                dtype=x.dtype,
            )

        ffn_out = self.dropout(self.ffn(x))
        x = self.norm3(x + ffn_out if self.use_residual else ffn_out)
        if return_attention:
            return x, self_weights, cross_weights
        return x
