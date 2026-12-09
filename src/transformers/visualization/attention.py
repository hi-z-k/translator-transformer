"""Attention maps and attention heatmaps for the translation experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import PAD_ID, SOS_ID
from ..generate import translate
from .shared import (
    _decode_ids,
    _decode_limit,
    _model_device,
    _pyplot,
    _save,
    _source_ids,
    _squeeze_batch,
    _to_numpy,
    _token_labels,
)


_KINDS = ("encoder", "decoder", "cross")


# ----------------------------------------------------------------------
# Attention maps
# ----------------------------------------------------------------------
@torch.no_grad()
def attention_maps(
    model: Any,
    source: Any,
    src_tok: Any = None,
    tgt_tok: Any = None,
    *,
    reference: str | None = None,
    max_len: int | None = None,
    beam_width: int = 1,
    device: str | torch.device | None = None,
) -> dict[str, Any]:
    """Return real attention weights for one source-only translation.

    ``source`` may be raw text (then ``src_tok`` is required) or a sequence of
    source ids.  The translation is generated without the reference, then a
    single teacher-free forward pass collects encoder self-attention, decoder
    self-attention and cross-attention.

    The result contains::

        source, reference, translation,
        src_tokens, tgt_tokens,
        attention = {"encoder": [...], "decoder": [...], "cross": [...]}

    Each attention entry is one NumPy array per layer with shape
    ``(heads, query_len, key_len)``.
    """

    model_device = torch.device(device) if device is not None else _model_device(model)
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    try:
        source_ids = _source_ids(source, src_tok)
        limit = _decode_limit(model, max_len)
        generated = translate(
            model,
            source,
            src_tok,
            None,
            max_len=limit,
            beam_width=beam_width,
            device=model_device,
        )
        generated_ids = [int(token) for token in generated]
        generated_ids = [token for token in generated_ids if token != PAD_ID]

        decoder_ids = [SOS_ID, *generated_ids][:limit]
        src_tensor = torch.tensor([source_ids], dtype=torch.long, device=model_device)
        tgt_tensor = torch.tensor([decoder_ids], dtype=torch.long, device=model_device)

        _, attention = model(
            src_tensor,
            tgt_tensor,
            return_attention=True,
        )
    finally:
        if was_training and hasattr(model, "train"):
            model.train()

    if not isinstance(attention, Mapping):
        raise TypeError("model must return an attention mapping when return_attention=True")

    arrays = {
        kind: [_squeeze_batch(_to_numpy(weights)) for weights in attention.get(kind, [])]
        for kind in _KINDS
    }
    translation = _decode_ids(tgt_tok, generated_ids) if tgt_tok is not None else generated_ids

    return {
        "source": source,
        "reference": reference,
        "translation": translation,
        "source_ids": list(source_ids),
        "target_ids": list(decoder_ids),
        "src_tokens": _token_labels(source_ids, src_tok),
        "tgt_tokens": _token_labels(decoder_ids, tgt_tok),
        "attention": arrays,
    }


def plot_attention_grid(
    weights: Any,
    *,
    query_tokens: Sequence[str] | None = None,
    key_tokens: Sequence[str] | None = None,
    title: str | None = None,
    path: str | Path | None = None,
    cmap: str = "Blues",
) -> Any:
    """Draw one attention heatmap per layer and head.

    ``weights`` is a per-layer list of ``(heads, q, k)`` arrays, or a
    ``(layers, heads, q, k)`` array/tensor.
    """

    plt = _pyplot()
    grid = _as_attention_grid(weights)
    layers, heads, q_len, k_len = grid.shape

    fig, axes = plt.subplots(
        layers,
        heads,
        figsize=(max(3.2, 3.0 * heads), max(2.6, 2.5 * layers)),
        squeeze=False,
    )
    image = None
    for layer in range(layers):
        for head in range(heads):
            ax = axes[layer, head]
            image = ax.imshow(
                grid[layer, head],
                cmap=cmap,
                vmin=0.0,
                vmax=max(1.0, float(grid[layer, head].max())),
                aspect="auto",
                interpolation="nearest",
            )
            ax.set_title(f"layer {layer + 1}, head {head + 1}", fontsize=9)
            if key_tokens is not None and len(key_tokens) == k_len:
                ax.set_xticks(range(k_len))
                ax.set_xticklabels(key_tokens, rotation=45, ha="right", fontsize=7)
            if query_tokens is not None and len(query_tokens) == q_len:
                ax.set_yticks(range(q_len))
                ax.set_yticklabels(query_tokens, fontsize=7)
            ax.tick_params(length=0)

    fig.suptitle(title or "Attention weights", fontsize=11)
    fig.tight_layout()
    if image is not None:
        fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.8, label="weight")
    _save(fig, path)
    return fig


def plot_attention(
    maps: Mapping[str, Any],
    kind: str = "encoder",
    *,
    path: str | Path | None = None,
    title: str | None = None,
) -> Any:
    """Plot encoder, decoder or cross attention from :func:`attention_maps`."""

    if kind not in _KINDS:
        raise ValueError(f"kind must be one of {_KINDS}, got {kind!r}")
    attention = maps.get("attention", maps)
    if kind not in attention or not attention[kind]:
        raise ValueError(f"no {kind!r} attention weights in the map")

    source_tokens = maps.get("src_tokens")
    target_tokens = maps.get("tgt_tokens")
    if kind == "encoder":
        query_tokens, key_tokens = source_tokens, source_tokens
    elif kind == "decoder":
        query_tokens, key_tokens = target_tokens, target_tokens
    else:
        query_tokens, key_tokens = target_tokens, source_tokens

    if title is None:
        title = f"{kind.capitalize()} attention"
        if maps.get("source"):
            title += f"\n{maps['source']}"
    return plot_attention_grid(
        attention[kind],
        query_tokens=query_tokens,
        key_tokens=key_tokens,
        title=title,
        path=path,
    )


def plot_attention_heatmaps(
    maps: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    *,
    outdir: str | Path | None = None,
    prefix: str = "attention",
    kinds: Sequence[str] = _KINDS,
) -> dict[str, Any]:
    """Plot all attention kinds for one or several sentences.

    When ``outdir`` is given, files are named ``<prefix>_<kind>.png`` for one
    sentence and ``<prefix>_<sentence>_<kind>.png`` for several.
    """

    single = isinstance(maps, Mapping)
    items = [maps] if single else list(maps)
    directory = Path(outdir) if outdir is not None else None
    figures: dict[str, Any] = {}

    for sentence_index, item in enumerate(items):
        base = prefix if single else f"{prefix}_{sentence_index:02d}"
        for kind in kinds:
            if kind not in item.get("attention", {}):
                continue
            key = kind if single else f"{sentence_index}_{kind}"
            filename = None
            if directory is not None:
                filename = directory / f"{base}_{kind}.png"
            figures[key] = plot_attention(item, kind=kind, path=filename)

    return figures


def plot_sequence_attention(
    model: Any,
    source: Any,
    src_tok: Any = None,
    tgt_tok: Any = None,
    *,
    reference: str | None = None,
    max_len: int | None = None,
    beam_width: int = 1,
    device: str | torch.device | None = None,
    outdir: str | Path | None = None,
    prefix: str = "attention",
) -> dict[str, Any]:
    """Convenience wrapper: generate one sentence and plot all attention kinds."""

    maps = attention_maps(
        model,
        source,
        src_tok,
        tgt_tok,
        reference=reference,
        max_len=max_len,
        beam_width=beam_width,
        device=device,
    )
    return plot_attention_heatmaps(maps, outdir=outdir, prefix=prefix)


# ----------------------------------------------------------------------
# Attention grid helpers
# ----------------------------------------------------------------------
def _as_attention_grid(weights: Any) -> np.ndarray:
    if isinstance(weights, Mapping):
        weights = weights.get("attention", weights)
    if isinstance(weights, (list, tuple)):
        arrays = []
        for item in weights:
            array = _to_numpy(item)
            if array.ndim == 4 and array.shape[0] == 1:
                array = array[0]
            if array.ndim == 2:
                array = array[None, :, :]
            if array.ndim != 3:
                raise ValueError("each attention layer must have shape (heads, q, k)")
            arrays.append(array)
        if not arrays:
            raise ValueError("attention weights are empty")
        grid = np.stack(arrays, axis=0)
    else:
        array = _to_numpy(weights)
        if array.ndim == 4:
            grid = array
        elif array.ndim == 3:
            grid = array[None, :, :, :]
        elif array.ndim == 2:
            grid = array[None, None, :, :]
        else:
            raise ValueError("attention weights must have 2, 3 or 4 dimensions")
    if grid.ndim != 4:
        raise ValueError("attention grid must have shape (layers, heads, q, k)")
    return grid
