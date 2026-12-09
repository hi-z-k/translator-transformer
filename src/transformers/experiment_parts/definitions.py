"""The experiment variants and working hypotheses from ``SPEC.md``."""

from __future__ import annotations

from typing import Any

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "no_pe": {"positional": "none"},
    "one_head": {"n_heads": 1},
    "ffn128": {"d_ff": 128},
    "no_cross": {"use_cross_attention": False},
    "no_causal": {"use_causal_mask": False},
    "no_padding": {"use_padding_mask": False},
    "no_residual": {"use_residual": False},
}
"""The six configurations from SPEC.md plus the four extra one-factor ablations,
as ``Config`` overrides.  Each ablation changes exactly one bool flag."""

SUITE: tuple[str, ...] = (
    "baseline",
    "no_pe",
    "one_head",
    "ffn128",
    "no_cross",
    "no_causal",
    "no_padding",
    "no_residual",
)
"""Order used by :func:`run_suite`."""

HYPOTHESES: dict[str, str] = {
    "baseline": (
        "A post-norm Transformer with sinusoidal positions learns a useful "
        "translation signal on the fixed training budget."
    ),
    "no_pe": (
        "Without positional information the model cannot tell word order, so "
        "both training and held-out accuracy should get worse."
    ),
    "one_head": (
        "One head has half the parallel subspaces of the baseline; with a tiny "
        "model it may still fit, but it should be weaker or noisier."
    ),
    "ffn128": (
        "A wider feed-forward layer adds capacity; with only 2,000 pairs it may "
        "fit the training data better without clearly improving held-out accuracy."
    ),
    "no_cross": (
        "Without cross attention the decoder cannot condition on the source, so "
        "it should fall back to its own token history and lose translation signal."
    ),
    "no_causal": (
        "Without the causal mask the decoder can peek at future tokens while "
        "attending, so generations may drift; training should also leak targets "
        "into earlier positions."
    ),
    "no_padding": (
        "Without a padding mask the model attends to ``<PAD>`` keys; real-token "
        "outputs should get worse on padded batches."
    ),
    "no_residual": (
        "Without residual connections the post-norm sublayer inputs start from "
        "zero, which should hurt the residual stream's ability to carry depth."
    ),
}
"""Working hypotheses, written before the runs as the spec asks."""


__all__ = [
    "EXPERIMENTS",
    "HYPOTHESES",
    "SUITE",
]
