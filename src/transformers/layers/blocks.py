"""Post-norm encoder and decoder blocks.

The implementations live in :mod:`transformers.layers.encoder_block` and
:mod:`transformers.layers.decoder_block` (one class per file); this module
re-exports them under the historical name so existing imports keep working.
"""

from __future__ import annotations

from transformers.layers.decoder_block import DecoderBlock
from transformers.layers.encoder_block import EncoderBlock

__all__ = ["DecoderBlock", "EncoderBlock"]
