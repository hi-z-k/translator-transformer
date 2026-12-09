"""Heatmaps and plots for the translation experiments.

Everything here is a plain function that returns a Matplotlib ``Figure`` and,
when ``path`` is given, also writes a PNG.  The notebook can therefore display
the returned figure directly while experiment runs save their own copies::

    maps = attention_maps(model, "the book is on the table", src_tok, tgt_tok)
    plot_attention_heatmaps(maps, outdir="runs/baseline/figures")

    plot_positional_encoding(cfg=cfg, path="positions.png")
    plot_masks(pad_id=cfg.pad_id, path="masks.png")
    plot_loss_curves(suite, path="loss.png")

Attention arrays are kept as plain NumPy values with shape
``(layers, heads, query_len, key_len)``; one image is drawn per layer and head.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from .config import EOS_ID, PAD_ID, SOS_ID
from .generate import translate
from .layers.positional import SinusoidalPE
from .masks import make_causal_mask, make_decoder_mask, make_padding_mask


_SPECIAL_NAMES = {
    PAD_ID: "<PAD>",
    1: "<UNK>",
    SOS_ID: "<SOS>",
    EOS_ID: "<EOS>",
}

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
# Positions and masks
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Loss curves
# ----------------------------------------------------------------------
def plot_loss_curves(
    runs: Any,
    *,
    path: str | Path | None = None,
    title: str | None = None,
) -> Any:
    """Plot train and held-out loss curves for one or many runs.

    ``runs`` may be a single history dict, a list of histories, one experiment
    result, a mapping of experiment names to results, or a full suite result.
    """

    plt = _pyplot()
    curves = list(_iter_histories(runs))
    if not curves:
        raise ValueError("no loss histories found in runs")

    fig, axes = plt.subplots(1, 2, figsize=(10.0, 4.0), sharex=True)
    plotted = 0
    for label, history in curves:
        train_loss = history.get("train_loss") or []
        heldout_loss = history.get("heldout_loss") or []
        if train_loss:
            epochs = range(1, len(train_loss) + 1)
            axes[0].plot(epochs, train_loss, marker=".", markersize=3, label=label)
            plotted += 1
        if heldout_loss:
            epochs = range(1, len(heldout_loss) + 1)
            axes[1].plot(epochs, heldout_loss, marker=".", markersize=3, label=label)

    for ax, panel_title in zip(axes, ("Train loss", "Held-out loss")):
        ax.set_title(panel_title)
        ax.set_xlabel("epoch")
        ax.set_ylabel("cross-entropy (padding ignored)")
        ax.grid(alpha=0.25)
        if plotted:
            ax.legend(fontsize=7, frameon=False)

    fig.suptitle(title or "Loss curves", fontsize=11)
    fig.tight_layout()
    _save(fig, path)
    return fig


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _pyplot():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "visualisation needs matplotlib; install it with "
            "`python -m pip install matplotlib`"
        ) from exc
    return plt


def _save(fig: Any, path: str | Path | None) -> None:
    if path is None:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destination, dpi=150, bbox_inches="tight")


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


def _decode_limit(model: Any, max_len: int | None) -> int:
    limit = 30 if max_len is None else int(max_len)
    positional = getattr(model, "positional", None)
    positional_max = getattr(positional, "max_len", None)
    if positional_max:
        limit = min(limit, int(positional_max))
    return max(1, limit)


def _source_ids(source: Any, src_tok: Any) -> list[int]:
    if isinstance(source, str):
        if src_tok is None:
            raise ValueError("src_tok is required when source is text")
        return [int(token) for token in src_tok.encode(source).ids]

    if torch.is_tensor(source):
        values = source.detach().cpu().reshape(-1).tolist()
    else:
        values = list(source)
        if values and isinstance(values[0], (list, tuple)):
            values = list(values[0])
    ids = [int(token) for token in values]
    if not ids:
        raise ValueError("source must contain at least one token")
    return ids


def _as_ids_2d(ids: Any) -> torch.Tensor:
    if torch.is_tensor(ids):
        tensor = ids.detach().to(dtype=torch.long)
    else:
        tensor = torch.tensor(list(ids), dtype=torch.long)
    if tensor.dim() == 1:
        tensor = tensor.unsqueeze(0)
    if tensor.dim() != 2:
        raise ValueError("ids must be 1D or a batch of 1D sequences")
    return tensor


def _token_labels(ids: Sequence[int], tokenizer: Any) -> list[str]:
    labels: list[str] = []
    for token_id in ids:
        token_id = int(token_id)
        if token_id in _SPECIAL_NAMES:
            labels.append(_SPECIAL_NAMES[token_id])
            continue

        text = None
        if tokenizer is not None and hasattr(tokenizer, "decode"):
            try:
                text = tokenizer.decode([token_id], skip_special_tokens=False)
            except TypeError:
                text = tokenizer.decode([token_id])
            except Exception:
                text = None
        if not text and tokenizer is not None and hasattr(tokenizer, "id_to_token"):
            try:
                text = tokenizer.id_to_token(token_id)
            except Exception:
                text = None
        clean = " ".join(str(text).split()) if text else str(token_id)
        labels.append(clean or str(token_id))
    return labels


def _decode_ids(tokenizer: Any, ids: Sequence[int]) -> str:
    if tokenizer is None:
        return " ".join(str(token) for token in ids)
    if hasattr(tokenizer, "decode"):
        try:
            return tokenizer.decode(list(ids), skip_special_tokens=True)
        except TypeError:
            return tokenizer.decode(list(ids))
    return " ".join(str(token) for token in ids)


def _to_numpy(value: Any) -> np.ndarray:
    if torch.is_tensor(value):
        value = value.detach().cpu().numpy()
    return np.asarray(value, dtype=float)


def _squeeze_batch(array: np.ndarray) -> np.ndarray:
    if array.ndim == 4 and array.shape[0] == 1:
        return array[0]
    return array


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


_HISTORY_METADATA = {
    "summary",
    "settings",
    "base_settings",
    "base_config",
    "overrides",
    "hypotheses",
    "config",
    "predictions",
    "checkpoints",
    "checkpoint_dir",
    "result_path",
    "experiment_dir",
    "output_dir",
    "seeds",
}


def _iter_histories(value: Any, prefix: str = ""):
    """Yield ``(label, history)`` pairs from nested result dictionaries."""

    if value is None:
        return

    if isinstance(value, Mapping):
        if "train_loss" in value:
            yield prefix or str(value.get("name", "run")), value
            return

        if isinstance(value.get("history"), Mapping):
            yield _node_label(value, prefix), value["history"]
            return

        if isinstance(value.get("runs"), Sequence) and not isinstance(value["runs"], str):
            for index, run in enumerate(value["runs"]):
                fallback = f"{prefix or value.get('name', 'run')}[{index}]"
                label = run.get("name", fallback) if isinstance(run, Mapping) else fallback
                if isinstance(run, Mapping) and run.get("seed") is not None:
                    label = f"{label} seed {run['seed']}"
                yield from _iter_histories(run, str(label))
            return

        for key, child in value.items():
            if key in _HISTORY_METADATA:
                continue
            if isinstance(child, (str, int, float, bool)) or child is None:
                continue
            child_prefix = f"{prefix}/{key}" if prefix else str(key)
            yield from _iter_histories(child, child_prefix)
        return

    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        for index, item in enumerate(value):
            child_prefix = f"{prefix}[{index}]" if prefix else f"run {index}"
            yield from _iter_histories(item, child_prefix)


def _node_label(node: Mapping[str, Any], fallback: str) -> str:
    name = str(node.get("name", fallback or "run"))
    seed = node.get("seed")
    if seed is not None:
        return f"{name} seed {seed}"
    return name


# Friendly aliases for notebook cells and external callers.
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
