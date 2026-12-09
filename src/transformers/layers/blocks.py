"""Post-norm encoder and decoder blocks.

Each sub-layer output is ``LayerNorm(x + Dropout(sub_layer(x)))``.  Attention
weights are returned when asked so the visualisation code can read real weights.
"""

from __future__ import annotations

from torch import nn

from transformers.layers.attention import MultiHeadAttention
from transformers.layers.ffn import FFN


class EncoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        mask=None,
        return_attention: bool = False,
    ):
        attended, weights = self.self_attention(
            x, x, x, mask, return_weights=True
        )
        x = self.norm1(x + self.dropout(attended))
        x = self.norm2(x + self.dropout(self.ffn(x)))
        if return_attention:
            return x, weights
        return x


class DecoderBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, dropout: float = 0.0) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.cross_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.norm3 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)

    def forward(
        self,
        x,
        memory,
        self_mask=None,
        cross_mask=None,
        return_attention: bool = False,
    ):
        attended, self_weights = self.self_attention(
            x, x, x, self_mask, return_weights=True
        )
        x = self.norm1(x + self.dropout(attended))

        attended, cross_weights = self.cross_attention(
            x, memory, memory, cross_mask, return_weights=True
        )
        x = self.norm2(x + self.dropout(attended))

        x = self.norm3(x + self.dropout(self.ffn(x)))
        if return_attention:
            return x, self_weights, cross_weights
        return x
