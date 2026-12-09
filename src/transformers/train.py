from __future__ import annotations

from pathlib import Path
from typing import Any, Callable, Iterable

import torch
from torch import nn

from .evaluate import evaluate_loss, token_accuracy
from .utils import Timer, get_device, save_checkpoint, set_seed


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


def training_step(
    model: Any,
    batch: Any,
    optimizer: torch.optim.Optimizer,
    *,
    criterion: nn.Module | None = None,
    pad_id: int = 0,
    device: str | torch.device | None = None,
) -> dict[str, float]:
    """Run one training step.

    Expects batch as (src, decoder_input, labels). Padding labels are ignored.
    """
    if device is None:
        try:
            device = next(model.parameters()).device
        except StopIteration:
            device = torch.device("cpu")
    device = torch.device(device)
    criterion = criterion or nn.CrossEntropyLoss(ignore_index=pad_id)

    src, dec_in, labels = _unpack_batch(batch)
    src = src.to(device)
    dec_in = dec_in.to(device)
    labels = labels.to(device)

    if hasattr(model, "train"):
        model.train()
    optimizer.zero_grad(set_to_none=True)
    logits = _forward_logits(model, src, dec_in)
    loss = criterion(logits.reshape(-1, logits.size(-1)), labels.reshape(-1))
    loss.backward()
    optimizer.step()

    with torch.no_grad():
        preds = logits.argmax(dim=-1)
        mask = labels.ne(pad_id)
        total = mask.sum().item()
        correct = (preds.eq(labels) & mask).sum().item()
        acc = float(correct / total) if total else 0.0

    return {"loss": float(loss.item()), "token_accuracy": acc}


def _make_optimizer(model: Any, cfg: Any) -> torch.optim.Optimizer:
    lr = float(getattr(cfg, "lr", getattr(cfg, "learning_rate", 3e-4)))
    betas = tuple(getattr(cfg, "betas", (0.9, 0.98)))
    eps = float(getattr(cfg, "eps", 1e-9))
    weight_decay = float(getattr(cfg, "weight_decay", 0.0))
    return torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)


class _WarmupSchedule:
    """Linear learning-rate warmup over the first ``warmup_steps`` updates."""

    def __init__(self, optimizer: torch.optim.Optimizer, warmup_steps: int) -> None:
        self.optimizer = optimizer
        self.warmup_steps = max(1, int(warmup_steps))
        self.base_lrs = [float(group["lr"]) for group in optimizer.param_groups]
        self.step_count = 0

    def step(self) -> None:
        # Called before the optimizer update so the first update already uses
        # the warmed-up (small) learning rate.
        self.step_count += 1
        scale = min(1.0, self.step_count / self.warmup_steps)
        for group, base_lr in zip(self.optimizer.param_groups, self.base_lrs):
            group["lr"] = base_lr * scale

    def current_lrs(self) -> list[float]:
        return [float(group["lr"]) for group in self.optimizer.param_groups]


def _make_scheduler(optimizer: torch.optim.Optimizer, cfg: Any) -> _WarmupSchedule | None:
    if cfg is None:
        return None
    warmup_steps = int(getattr(cfg, "warmup_steps", 0) or 0)
    if warmup_steps <= 0:
        return None
    return _WarmupSchedule(optimizer, warmup_steps)


def _materialize_batches(batches: Iterable[Any]) -> list[Any]:
    """Turn a one-shot batch iterable into a reusable list."""
    if isinstance(batches, (list, tuple)):
        return list(batches)
    return list(batches)


def _epoch_source(
    source: Any,
    method: str | None = None,
) -> Callable[[], list[Any]] | None:
    """Return a callable that produces a fresh batch list for one epoch.

    Lists/tuples and one-shot iterables are materialized once and reused. A
    callable (or a ``method`` on a data container) is treated as an epoch
    factory: it is called again every epoch, so generators cannot be consumed
    after the first pass.
    """
    if source is None:
        return None

    if method is not None and hasattr(source, method):
        producer = getattr(source, method)
        if callable(producer):
            return lambda: _materialize_batches(producer())
        return lambda: _materialize_batches(producer)

    if callable(source) and not isinstance(source, (list, tuple)):
        return lambda: _materialize_batches(source())

    batches = _materialize_batches(source)
    return lambda: batches


def _epoch_train(
    model: Any,
    batches: Iterable[Any],
    optimizer: torch.optim.Optimizer,
    *,
    criterion: nn.Module,
    pad_id: int,
    device: torch.device,
    scheduler: _WarmupSchedule | None = None,
) -> dict[str, Any]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    steps = 0
    learning_rates: list[float] = []

    for batch in batches:
        if scheduler is not None:
            scheduler.step()
        metrics = training_step(
            model,
            batch,
            optimizer,
            criterion=criterion,
            pad_id=pad_id,
            device=device,
        )
        if scheduler is not None:
            learning_rates.extend(scheduler.current_lrs())
        src, _, labels = _unpack_batch(batch)
        _ = src  # unpack keeps validation of batch structure
        labels = labels.to(device)
        mask = labels.ne(pad_id)
        tokens = int(mask.sum().item())
        total_tokens += tokens
        total_correct += int(round(metrics["token_accuracy"] * tokens))
        total_loss += metrics["loss"]
        steps += 1

    return {
        "loss": total_loss / steps if steps else 0.0,
        "token_accuracy": float(total_correct / total_tokens) if total_tokens else 0.0,
        "learning_rate": learning_rates,
    }


def train_model(
    model: Any,
    train_batches: Iterable[Any] | Any,
    heldout_batches: Iterable[Any] | Any = None,
    cfg: Any = None,
    *,
    optimizer: torch.optim.Optimizer | None = None,
    device: str | torch.device | None = None,
    epochs: int | None = None,
    pad_id: int = 0,
    checkpoint_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Run a small training loop.

    Accepts either prebuilt batch iterables or a data object with
    `train_batches()`/`heldout_batches()` style access. Returns history.
    """
    if cfg is not None and getattr(cfg, "seed", None) is not None:
        set_seed(int(cfg.seed))

    if epochs is None:
        epochs = int(getattr(cfg, "epochs", 1) if cfg is not None else 1)
    if device is None:
        device = getattr(cfg, "device", None) if cfg is not None else None
        device = device or get_device()
    device = torch.device(device)

    if checkpoint_dir is None and cfg is not None:
        checkpoint_dir = getattr(cfg, "checkpoint_dir", None)
    if checkpoint_dir is not None:
        checkpoint_dir = Path(checkpoint_dir)
        checkpoint_dir.mkdir(parents=True, exist_ok=True)

    # Accept prebuilt batches, one-shot iterables, epoch factories, or a data
    # container with ``train_batches()`` / ``heldout_batches()`` methods.
    train_method = "train_batches" if hasattr(train_batches, "train_batches") else None
    train_source = _epoch_source(train_batches, train_method)
    if heldout_batches is not None:
        heldout_method = (
            "heldout_batches" if hasattr(heldout_batches, "heldout_batches") else None
        )
        eval_source = _epoch_source(heldout_batches, heldout_method)
    elif hasattr(train_batches, "heldout_batches"):
        eval_source = _epoch_source(train_batches, "heldout_batches")
    else:
        eval_source = None

    if optimizer is None:
        if cfg is None:
            raise ValueError("cfg or optimizer is required")
        optimizer = _make_optimizer(model, cfg)

    scheduler = _make_scheduler(optimizer, cfg)
    criterion = nn.CrossEntropyLoss(ignore_index=pad_id)
    model.to(device)

    history: dict[str, Any] = {
        "train_loss": [],
        "train_token_accuracy": [],
        "heldout_loss": [],
        "heldout_token_accuracy": [],
        "epoch_seconds": [],
        "learning_rate": [],
        "device": str(device),
    }

    timer = Timer()
    best_acc = -1.0
    for epoch in range(1, epochs + 1):
        epoch_timer = Timer()
        train_epoch_batches = train_source() if train_source is not None else []
        eval_epoch_batches = eval_source() if eval_source is not None else None
        train_metrics = _epoch_train(
            model,
            train_epoch_batches,
            optimizer,
            criterion=criterion,
            pad_id=pad_id,
            device=device,
            scheduler=scheduler,
        )
        history["train_loss"].append(train_metrics["loss"])
        history["train_token_accuracy"].append(train_metrics["token_accuracy"])
        history["learning_rate"].extend(train_metrics["learning_rate"])

        if eval_epoch_batches is not None:
            # Both metrics read the same materialized list, so evaluating one
            # does not exhaust the other.
            heldout_loss = evaluate_loss(model, eval_epoch_batches, pad_id=pad_id, device=device)
            heldout_acc = token_accuracy(model, eval_epoch_batches, pad_id=pad_id, device=device)
        else:
            heldout_loss = 0.0
            heldout_acc = 0.0
        history["heldout_loss"].append(heldout_loss)
        history["heldout_token_accuracy"].append(heldout_acc)
        history["epoch_seconds"].append(epoch_timer.seconds())

        is_best = heldout_acc >= best_acc
        if is_best:
            best_acc = heldout_acc
        if checkpoint_dir is not None:
            payload_config = vars(cfg) if cfg is not None and hasattr(cfg, "__dict__") else {}
            metrics = {
                "train_loss": train_metrics["loss"],
                "train_token_accuracy": train_metrics["token_accuracy"],
                "heldout_loss": heldout_loss,
                "heldout_token_accuracy": heldout_acc,
            }
            save_checkpoint(
                checkpoint_dir / "last.pt",
                model=model,
                optimizer=optimizer,
                epoch=epoch,
                config=payload_config,
                metrics=metrics,
            )
            if is_best:
                save_checkpoint(
                    checkpoint_dir / "best.pt",
                    model=model,
                    optimizer=optimizer,
                    epoch=epoch,
                    config=payload_config,
                    metrics=metrics,
                )

        print(
            f"epoch={epoch} train_loss={train_metrics['loss']:.4f} "
            f"train_acc={train_metrics['token_accuracy']:.4f} "
            f"heldout_loss={heldout_loss:.4f} heldout_acc={heldout_acc:.4f}"
        )

    history["total_seconds"] = timer.seconds()
    history["best_heldout_token_accuracy"] = best_acc if best_acc >= 0 else 0.0
    return history
