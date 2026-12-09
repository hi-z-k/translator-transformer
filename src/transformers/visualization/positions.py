"""Positional-encoding plots for the translation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..layers.positional import SinusoidalPE
from .shared import _pyplot, _save


def plot_positional_encoding(
    cfg: Any = None,
    *,
    d_model: int | None = None,
    max_len: int | None = None,
    path: str | Path | None = None,
    title: str | None = None,
) -> Any:
    """Draw the fixed sinusoidal positional-encoding matrix."""

    plt = _pyplot()
    d_model = int(d_model if d_model is not None else getattr(cfg, "d_model", 32))
    max_len = int(max_len if max_len is not None else getattr(cfg, "max_len", 64))
    table = SinusoidalPE(d_model, max_len).pe.detach().cpu().numpy()

    fig, ax = plt.subplots(figsize=(7.0, 4.5))
    image = ax.imshow(table.T, cmap="RdBu", aspect="auto", origin="lower")
    ax.set_xlabel("position")
    ax.set_ylabel("embedding dimension")
    ax.set_title(title or f"Sinusoidal positional encoding (d_model={d_model})")
    fig.colorbar(image, ax=ax, shrink=0.85, label="value")
    fig.tight_layout()
    _save(fig, path)
    return fig
