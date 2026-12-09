"""Name -> class lookups so parts can be swapped from ``Config`` alone.

To add a variant later: define the class, register it here under a name, and set
that name in the config.  No experiment has to edit model code.
"""

from __future__ import annotations

from transformers.layers.attention import MultiHeadAttention
from transformers.layers.blocks import DecoderBlock, EncoderBlock
from transformers.layers.ffn import FFN
from transformers.layers.positional import NoPE, SinusoidalPE

POSITIONAL = {
    "sinusoidal": SinusoidalPE,
    "none": NoPE,
}

ATTENTION = {
    "multihead": MultiHeadAttention,
}

FFN_REGISTRY = {
    "ffn": FFN,
}

ENCODER_BLOCK = {
    "post_norm": EncoderBlock,
}

DECODER_BLOCK = {
    "post_norm": DecoderBlock,
}

POSITIONAL_ALIASES = {
    "sin": "sinusoidal",
    "sinusoid": "sinusoidal",
    "nope": "none",
    "identity": "none",
}


def _lookup(registry: dict, name: str, kind: str):
    key = str(name).lower()
    if kind == "positional":
        key = POSITIONAL_ALIASES.get(key, key)
    if key not in registry:
        known = ", ".join(sorted(registry))
        raise KeyError(f"unknown {kind} {name!r}; registered: {known}")
    return registry[key]


def get_positional(name: str):
    return _lookup(POSITIONAL, name, "positional")


def get_attention(name: str):
    return _lookup(ATTENTION, name, "attention")


def get_ffn(name: str):
    return _lookup(FFN_REGISTRY, name, "ffn")


def get_encoder_block(name: str):
    return _lookup(ENCODER_BLOCK, name, "encoder block")


def get_decoder_block(name: str):
    return _lookup(DECODER_BLOCK, name, "decoder block")
