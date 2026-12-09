"""Heatmaps and plots for the translation experiments.

The implementation lives in focused modules under
:mod:`transformers.visualization` (attention, masks, positions, loss and the
shared helpers they use).  This module re-exports that public API so existing
imports such as ``from transformers import viz`` keep working.
"""

from __future__ import annotations

from .visualization import (
    attention_maps,
    plot_attention,
    plot_attention_grid,
    plot_attention_heatmaps,
    plot_sequence_attention,
    plot_loss_curves,
    plot_masks,
    plot_positional_encoding,
    plot_positions,
    plot_positional,
    plot_mask,
    plot_loss,
    plot_attention_maps,
)

__all__ = [
    "attention_maps",
    "plot_attention",
    "plot_attention_grid",
    "plot_attention_heatmaps",
    "plot_sequence_attention",
    "plot_positional_encoding",
    "plot_masks",
    "plot_loss_curves",
    "plot_positions",
    "plot_positional",
    "plot_mask",
    "plot_loss",
    "plot_attention_maps",
]
