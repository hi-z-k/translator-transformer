"""The encoder-decoder Transformer, built from a Config.

The public contract:

    model = build_model(cfg, src_tok, tgt_tok)
    logits = model(src_ids, decoder_input_ids)
    logits, attention = model(src_ids, decoder_input_ids, return_attention=True)
    memory, src_mask = model.encode(src_ids)
    logits = model.decode(decoder_input_ids, memory, src_mask)

``attention`` maps ``"encoder"``, ``"decoder"`` and ``"cross"`` to one
per-layer list of ``(batch, heads, q_len, k_len)`` weight tensors.
"""

from __future__ import annotations

import math
from typing import Any

import torch
from torch import nn

from transformers.layers.decoder_block import DecoderBlock
from transformers.layers.encoder_block import EncoderBlock
from transformers.layers.sinusoidal import SinusoidalPE
from transformers.masks import make_padding_mask


class Transformer(nn.Module):
    """Small post-norm encoder-decoder Transformer written by hand."""

    def __init__(
        self,
        src_vocab_size: int,
        tgt_vocab_size: int,
        d_model: int,
        n_heads: int,
        d_ff: int,
        n_encoder_layers: int,
        n_decoder_layers: int,
        dropout: float = 0.0,
        max_len: int = 512,
        positional: nn.Module | None = None,
        pad_id: int = 0,
        use_cross_attention: bool = True,
        use_causal_mask: bool = True,
        use_padding_mask: bool = True,
        use_residual: bool = True,
    ) -> None:
        super().__init__()
        if d_model % n_heads != 0:
            raise ValueError(f"d_model {d_model} is not divisible by n_heads {n_heads}")

        self.d_model = d_model
        self.pad_id = pad_id
        self.src_embed = nn.Embedding(src_vocab_size, d_model, padding_idx=pad_id)
        self.tgt_embed = nn.Embedding(tgt_vocab_size, d_model, padding_idx=pad_id)
        self.scale = math.sqrt(d_model)
        self.embed_dropout = nn.Dropout(dropout)

        if positional is None:
            positional = SinusoidalPE(d_model, max_len)
        self.positional = positional

        self.use_cross_attention = use_cross_attention
        self.use_causal_mask = use_causal_mask
        self.use_padding_mask = use_padding_mask
        self.use_residual = use_residual

        self.encoder_layers = nn.ModuleList(
            EncoderBlock(d_model, n_heads, d_ff, dropout, use_residual=use_residual)
            for _ in range(n_encoder_layers)
        )
        self.decoder_layers = nn.ModuleList(
            DecoderBlock(
                d_model,
                n_heads,
                d_ff,
                dropout,
                use_cross_attention=use_cross_attention,
                use_causal_mask=use_causal_mask,
                use_residual=use_residual,
            )
            for _ in range(n_decoder_layers)
        )
        self.final_norm = nn.LayerNorm(d_model)
        self.output_layer = nn.Linear(d_model, tgt_vocab_size)

    # -- pieces -----------------------------------------------------------
    def _embed(self, ids: torch.Tensor, table: nn.Embedding) -> torch.Tensor:
        return self.positional(self.embed_dropout(table(ids) * self.scale))

    def _src_mask(self, src: torch.Tensor) -> torch.Tensor | None:
        """Padding mask for the source; ``None`` when padding is not masked."""
        if not self.use_padding_mask:
            return None
        return make_padding_mask(src, self.pad_id)

    def _target_mask(self, target: torch.Tensor) -> torch.Tensor | None:
        """Padding mask for the decoder target keys; ``None`` when not masked."""
        if not self.use_padding_mask:
            return None
        return make_padding_mask(target, self.pad_id).unsqueeze(1)

    def _cross_mask(self, memory_mask: torch.Tensor | None) -> torch.Tensor | None:
        """Source mask for cross attention; disabled when cross attention is off."""
        if not self.use_cross_attention or not self.use_padding_mask:
            return None
        return memory_mask

    def encode(self, src: torch.Tensor):
        """Return ``(memory, src_mask)`` for the source ids."""
        src_mask = self._src_mask(src)
        x = self._embed(src, self.src_embed)
        for layer in self.encoder_layers:
            x = layer(x, src_mask)
        return x, src_mask

    def decode(
        self,
        target: torch.Tensor,
        memory: torch.Tensor,
        memory_mask: torch.Tensor | None,
    ):
        """Return logits for ``target`` given encoder ``memory`` and its mask."""
        target_mask = self._target_mask(target)
        cross_mask = self._cross_mask(memory_mask)
        x = self._embed(target, self.tgt_embed)
        for layer in self.decoder_layers:
            x = layer(x, memory, target_mask, cross_mask)
        return self.output_layer(self.final_norm(x))

    # -- full pass --------------------------------------------------------
    def forward(
        self,
        src: torch.Tensor,
        decoder_input: torch.Tensor,
        return_attention: bool = False,
    ):
        src_mask = self._src_mask(src)
        x_enc = self._embed(src, self.src_embed)
        encoder_attention: list[torch.Tensor] = []
        for layer in self.encoder_layers:
            if return_attention:
                x_enc, weights = layer(x_enc, src_mask, return_attention=True)
                encoder_attention.append(weights)
            else:
                x_enc = layer(x_enc, src_mask)
        memory = x_enc

        target_mask = self._target_mask(decoder_input)
        x = self._embed(decoder_input, self.tgt_embed)

        decoder_attention: list[torch.Tensor] = []
        cross_attention: list[torch.Tensor] = []

        cross_mask = self._cross_mask(src_mask)

        for layer in self.decoder_layers:
            result = layer(
                x,
                memory,
                target_mask,
                cross_mask,
                return_attention=return_attention,
            )
            if return_attention:
                x, self_weights, cross_weights = result
                decoder_attention.append(self_weights)
                cross_attention.append(cross_weights)
            else:
                x = result

        logits = self.output_layer(self.final_norm(x))

        if not return_attention:
            return logits

        attention = {
            "encoder": encoder_attention,
            "decoder": decoder_attention,
            "cross": cross_attention,
        }
        return logits, attention


def build_model(cfg: Any, src_tok: Any, tgt_tok: Any) -> Transformer:
    """Build a ``Transformer`` from a ``Config`` and the two tokenizers."""
    d_model = int(_get(cfg, ("d_model",), 32))
    n_heads = int(_get(cfg, ("n_heads", "num_heads", "heads"), 2))
    d_ff = int(_get(cfg, ("d_ff", "ffn_dim", "dim_feedforward"), 64))
    dropout = float(_get(cfg, ("dropout",), 0.1))
    max_len = int(_get(cfg, ("max_len", "max_seq_len", "max_len_tokens"), 512))
    n_encoder_layers = int(
        _get(cfg, ("n_encoder_layers", "num_encoder_layers", "n_layers"), 2)
    )
    n_decoder_layers = int(
        _get(cfg, ("n_decoder_layers", "num_decoder_layers", "n_layers"), 2)
    )
    positional_name = str(_get(cfg, ("positional", "positional_encoding"), "sinusoidal"))

    positional = _build_positional(positional_name, d_model, max_len)
    pad_id = _token_id(src_tok, ("pad_id", "pad_token_id"), None)
    if pad_id is None:
        pad_id = int(_get(cfg, ("pad_id",), 0))

    use_cross_attention = bool(
        _get(cfg, ("use_cross_attention", "cross_attention", "cross"), True)
    )
    use_causal_mask = bool(_get(cfg, ("use_causal_mask", "causal_mask", "use_causal"), True))
    use_padding_mask = bool(
        _get(cfg, ("use_padding_mask", "padding_mask", "use_padding", "padding"), True)
    )
    use_residual = bool(_get(cfg, ("use_residual", "residual"), True))

    return Transformer(
        src_vocab_size=_vocab_size(src_tok),
        tgt_vocab_size=_vocab_size(tgt_tok),
        d_model=d_model,
        n_heads=n_heads,
        d_ff=d_ff,
        n_encoder_layers=n_encoder_layers,
        n_decoder_layers=n_decoder_layers,
        dropout=dropout,
        max_len=max_len,
        positional=positional,
        pad_id=pad_id,
        use_cross_attention=use_cross_attention,
        use_causal_mask=use_causal_mask,
        use_padding_mask=use_padding_mask,
        use_residual=use_residual,
    )


# -- small helpers --------------------------------------------------------
def _get(cfg: Any, names: tuple[str, ...], default):
    for name in names:
        if hasattr(cfg, name):
            return getattr(cfg, name)
    return default


def _vocab_size(tok: Any) -> int:
    size = getattr(tok, "vocab_size", None)
    if callable(size):
        size = size()
    if size is None:
        size = len(tok.get_vocab())
    return int(size)


def _token_id(tok: Any, names: tuple[str, ...], default: int | None) -> int | None:
    for name in names:
        value = getattr(tok, name, None)
        if value is not None:
            return int(value)
    for special in ("<PAD>", "[PAD]", "pad"):
        try:
            return int(tok.token_to_id(special))
        except (AttributeError, KeyError, TypeError):
            continue
    return default


def _build_positional(name: str, d_model: int, max_len: int) -> nn.Module:
    from transformers import registry  # local import keeps registry imports lazy

    cls = registry.get_positional(name)
    return cls(d_model, max_len)
