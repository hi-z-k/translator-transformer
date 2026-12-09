"""Mask plots for the translation experiments."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ..config import PAD_ID, SOS_ID
from ..masks import make_causal_mask, make_decoder_mask, make_padding_mask
from .shared import _as_ids_2d, _pyplot, _save


def plot_masks(
    src_ids: Any = None,
    tgt_ids: Any = None,
    *,
    pad_id: int = PAD_ID,
    path: str | Path | None = None,
) -> Any:
    """Draw a source padding mask, the causal mask and their decoder combination."""

    plt = _pyplot()
    if src_ids is None:
        src_ids = [5, 6, 7, 0, 0]
    if tgt_ids is None:
        tgt_ids = [SOS_ID, 6, 7, 8, PAD_ID]

    src = _as_ids_2d(src_ids)
    tgt = _as_ids_2d(tgt_ids)
    padding = make_padding_mask(src, pad_id)
    causal = make_causal_mask(tgt.size(1), device=tgt.device)
    decoder = make_decoder_mask(tgt, pad_id)

    fig, axes = plt.subplots(1, 3, figsize=(11.0, 3.4))
    panels = (
        (padding[0].cpu().numpy()[None, :], "Source padding mask", "key position"),
        (causal.cpu().numpy(), "Causal mask", "key position"),
        (decoder[0].cpu().numpy(), "Decoder mask\n(padding + causal)", "key position"),
    )
    for ax, (matrix, panel_title, xlabel) in zip(axes, panels):
        ax.imshow(matrix, cmap="Greys", vmin=0, vmax=1, aspect="auto", interpolation="nearest")
        ax.set_title(panel_title, fontsize=10)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("query position")
        ax.set_xticks(range(matrix.shape[1]))
        ax.set_yticks(range(matrix.shape[0]))
        ax.tick_params(length=0)

    fig.suptitle("True (light) = may attend, False (dark) = blocked", fontsize=10)
    fig.tight_layout()
    _save(fig, path)
    return fig
