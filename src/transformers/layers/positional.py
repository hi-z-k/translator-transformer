"""Positional encodings.

``NoPE`` and ``SinusoidalPE`` live in their own modules (one class per file);
this module re-exports them under the historical name so existing imports keep
working.
"""

from __future__ import annotations

from transformers.layers.nope import NoPE
from transformers.layers.sinusoidal import SinusoidalPE

__all__ = ["NoPE", "SinusoidalPE"]
