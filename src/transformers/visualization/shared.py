"""Shared helpers for the visualisation subpackage."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from ..config import EOS_ID, PAD_ID, SOS_ID


_SPECIAL_NAMES = {
    PAD_ID: "<PAD>",
    1: "<UNK>",
    SOS_ID: "<SOS>",
    EOS_ID: "<EOS>",
}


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
    """Write ``fig`` to ``path``; the figure is released once the file is saved."""
    if path is None:
        return
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    plt = _pyplot()
    fig.savefig(destination, dpi=150, bbox_inches="tight")
    plt.close(fig)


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
