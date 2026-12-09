"""Post-norm encoder block."""

from __future__ import annotations

from torch import nn

from transformers.layers.attention import MultiHeadAttention
from transformers.layers.ffn import FFN


class EncoderBlock(nn.Module):
    def __init__(
        self,
        d_model: int,
        n_heads: int,
        d_ff: int,
        dropout: float = 0.0,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        self.self_attention = MultiHeadAttention(d_model, n_heads, dropout)
        self.norm1 = nn.LayerNorm(d_model)
        self.ffn = FFN(d_model, d_ff, dropout)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout = nn.Dropout(dropout)
        self.use_residual = use_residual

    def forward(
        self,
        x,
        mask=None,
        return_attention: bool = False,
    ):
        attended, weights = self.self_attention(
            x, x, x, mask, return_weights=True
        )
        attn_out = self.dropout(attended)
        x = self.norm1(x + attn_out if self.use_residual else attn_out)
        ffn_out = self.dropout(self.ffn(x))
        x = self.norm2(x + ffn_out if self.use_residual else ffn_out)
        if return_attention:
            return x, weights
        return x
