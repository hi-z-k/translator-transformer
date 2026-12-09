from __future__ import annotations

from typing import Any, Iterable

import torch
from torch import nn


def _materialize_batches(batches: Any) -> list[Any]:
    """Accept an epoch factory or one-shot iterable and return a reusable list."""
    if callable(batches) and not isinstance(batches, (list, tuple)):
        batches = batches()
    if isinstance(batches, (list, tuple)):
        return list(batches)
    return list(batches)


def _unpack_batch(batch: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Accept (src, dec_in, labels) tuple or dict batch."""
    if isinstance(batch, dict):
        src = batch["src"]
        dec_in = batch.get("decoder_input", batch.get("tgt_in", batch.get("dec_in")))
        labels = batch.get("labels", batch.get("tgt_out"))
        return src, dec_in, labels
    if isinstance(batch, (tuple, list)) and len(batch) == 3:
        return batch[0], batch[1], batch[2]
    raise TypeError("batch must be (src, decoder_input, labels) or a dict with those fields")


def _forward_logits(model: Any, src: torch.Tensor, dec_in: torch.Tensor) -> torch.Tensor:
    # Preferred full forward interface.
    if callable(model):
        try:
            logits = model(src, dec_in)
        except TypeError:
            logits = model(src=src, decoder_input=dec_in)
    elif hasattr(model, "forward"):
        logits = model.forward(src, dec_in)
    else:
        raise TypeError("model must be callable")
    if logits.dim() != 3:
        raise ValueError(f"model must return logits with shape (batch, seq, vocab), got {tuple(logits.shape)}")
    return logits


def token_accuracy(
    model: Any,
    batches: Iterable[Any],
    *,
    pad_id: int = 0,
    device: str | torch.device | None = None,
) -> float:
    """Compute token accuracy excluding padding.

    `batches` yields (src, decoder_input, labels).
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    batches = _materialize_batches(batches)
    correct = 0
    total = 0
    with torch.no_grad():
        for batch in batches:
            src, dec_in, labels = _unpack_batch(batch)
            src = src.to(device)
            dec_in = dec_in.to(device)
            labels = labels.to(device)
            logits = _forward_logits(model, src, dec_in)
            preds = logits.argmax(dim=-1)
            mask = labels.ne(pad_id)
            correct += (preds.eq(labels) & mask).sum().item()
            total += mask.sum().item()

    if was_training and hasattr(model, "train"):
        model.train()

    return float(correct / total) if total else 0.0


def evaluate_loss(
    model: Any,
    batches: Iterable[Any],
    *,
    pad_id: int = 0,
    device: str | torch.device | None = None,
) -> float:
    """Average cross-entropy loss excluding padding."""
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    batches = _materialize_batches(batches)
    total_loss = 0.0
    total_batches = 0
    with torch.no_grad():
        for batch in batches:
            src, dec_in, labels = _unpack_batch(batch)
            src = src.to(device)
            dec_in = dec_in.to(device)
            labels = labels.to(device)
            logits = _forward_logits(model, src, dec_in)
            loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
            total_loss += float(loss.item())
            total_batches += 1

    if was_training and hasattr(model, "train"):
        model.train()

    return total_loss / total_batches if total_batches else 0.0
