"""Heatmaps and plots for the translation experiments.

The plotting code lives in focused submodules:

- :mod:`transformers.visualization.attention` for attention maps and heatmaps,
- :mod:`transformers.visualization.masks` for the mask plots,
- :mod:`transformers.visualization.positions` for the positional encoding,
- :mod:`transformers.visualization.loss` for the loss curves,
- :mod:`transformers.visualization.shared` for the small helpers they share.

:mod:`transformers.viz` re-exports this public API so existing imports keep
working.
"""

from __future__ import annotations

from .attention import (
    attention_maps,
    plot_attention,
    plot_attention_grid,
    plot_attention_heatmaps,
    plot_sequence_attention,
)
from .loss import plot_loss_curves
from .masks import plot_masks
from .positions import plot_positional_encoding

plot_positions = plot_positional_encoding
plot_positional = plot_positional_encoding
plot_mask = plot_masks
plot_loss = plot_loss_curves
plot_attention_maps = plot_attention_heatmaps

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
