"""Optional plotting helpers; a missing plotting backend must not lose a run."""

from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Callable

from ..config import Config


def _safe_figures(label: str, callback: Callable[[], None]) -> None:
    """Run plotting inside a warning guard so figures stay optional."""
    try:
        callback()
    except Exception as exc:  # pragma: no cover - environment dependent
        warnings.warn(f"could not make {label}: {exc}", RuntimeWarning, stacklevel=2)


def _plot_loss_curves(result: Any, path: Path) -> None:
    from .. import viz

    viz.plot_loss_curves(result, path=path)


def _plot_positions(cfg: Config, path: Path) -> None:
    from .. import viz

    viz.plot_positional_encoding(cfg=cfg, path=path)


def _plot_masks(cfg: Config, path: Path) -> None:
    from .. import viz

    viz.plot_masks(pad_id=cfg.pad_id, path=path)


def _plot_run_figures(
    *,
    model: Any,
    variant: Config,
    heldout: Sequence[tuple[str, str]],
    src_tok: Any,
    tgt_tok: Any,
    run_dir: Path,
    device: str,
    attention_examples: int,
) -> None:
    from .. import viz

    figures = run_dir / "figures"
    if str(variant.positional).lower() not in {"none", "nope", "identity"}:
        viz.plot_positional_encoding(
            cfg=variant,
            path=figures / "positional_encoding.png",
        )
    viz.plot_masks(pad_id=variant.pad_id, path=figures / "masks.png")

    max_len = min(int(variant.max_decode_len), int(variant.max_len))
    for index, (source, reference) in enumerate(heldout[:attention_examples]):
        maps = viz.attention_maps(
            model,
            source,
            src_tok,
            tgt_tok,
            reference=reference,
            max_len=max_len,
            beam_width=int(variant.beam_size),
            device=device,
        )
        viz.plot_attention_heatmaps(
            maps,
            outdir=figures,
            prefix=f"attention_{index:02d}",
        )


__all__ = [
    "_plot_loss_curves",
    "_plot_masks",
    "_plot_positions",
    "_plot_run_figures",
    "_safe_figures",
]
