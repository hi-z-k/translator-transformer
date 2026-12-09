"""Run one experiment seed: train, evaluate, predict and record the run."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from ..config import Config
from ..evaluate import evaluate_loss, token_accuracy
from ..generate import translate
from ..model import build_model
from ..train import train_model
from ..utils import Timer, save_json, set_seed

from .batches import _PairBatches
from .figures import _plot_run_figures, _safe_figures
from .variants import _config_dict


def _run_one(
    *,
    variant: Config,
    name: str,
    overrides: Mapping[str, Any],
    seed: int,
    train: Sequence[tuple[str, str]],
    heldout: Sequence[tuple[str, str]],
    src_tok: Any,
    tgt_tok: Any,
    experiment_dir: Path,
    num_examples: int,
    make_figures: bool,
    attention_examples: int,
) -> dict[str, Any]:
    set_seed(seed)
    model = build_model(variant, src_tok, tgt_tok)

    run_dir = experiment_dir / f"seed_{seed}"
    checkpoint_dir = run_dir / "checkpoints"
    train_batches = _PairBatches(
        train,
        src_tok,
        tgt_tok,
        int(variant.batch_size),
        seed=seed,
        max_len=int(variant.max_len),
    )
    heldout_batches = _PairBatches(
        heldout,
        src_tok,
        tgt_tok,
        int(variant.batch_size),
        seed=None,
        max_len=int(variant.max_len),
    )

    timer = Timer()
    history = train_model(
        model,
        train_batches,
        heldout_batches,
        variant,
        checkpoint_dir=checkpoint_dir,
    )
    runtime = timer.seconds()

    device = str(history.get("device") or _model_device(model))
    final_train_loss = _last(history.get("train_loss"), default=0.0)
    final_train_accuracy = _last(history.get("train_token_accuracy"), default=0.0)
    final_heldout_loss = _last(history.get("heldout_loss"), default=None)
    final_heldout_accuracy = _last(history.get("heldout_token_accuracy"), default=None)

    # Older or test-double training loops may not return held-out metrics.
    if final_heldout_loss is None:
        final_heldout_loss = evaluate_loss(model, heldout_batches, pad_id=variant.pad_id)
    if final_heldout_accuracy is None:
        final_heldout_accuracy = token_accuracy(model, heldout_batches, pad_id=variant.pad_id)

    predictions = _predict(model, heldout[:num_examples], src_tok, tgt_tok, variant, device)

    checkpoints = sorted(
        str(path.relative_to(run_dir))
        for path in checkpoint_dir.glob("*")
        if path.is_file()
    )
    run: dict[str, Any] = {
        "name": name,
        "seed": seed,
        "overrides": dict(overrides),
        "settings": _config_dict(variant),
        "device": device,
        "runtime_seconds": float(runtime),
        "training_seconds": float(history.get("total_seconds", 0.0)),
        "final_train_loss": float(final_train_loss),
        "final_train_token_accuracy": float(final_train_accuracy),
        "heldout_loss": float(final_heldout_loss),
        "heldout_token_accuracy": float(final_heldout_accuracy),
        "best_heldout_token_accuracy": float(
            history.get("best_heldout_token_accuracy", final_heldout_accuracy)
        ),
        "history": history,
        "predictions": predictions,
        "checkpoints": checkpoints,
        "checkpoint_dir": str(checkpoint_dir),
    }

    result_path = run_dir / "result.json"
    save_json(result_path, run)
    run["result_path"] = str(result_path)

    if make_figures:
        _safe_figures(
            "run figures",
            lambda: _plot_run_figures(
                model=model,
                variant=variant,
                heldout=heldout,
                src_tok=src_tok,
                tgt_tok=tgt_tok,
                run_dir=run_dir,
                device=device,
                attention_examples=attention_examples,
            ),
        )

    return run


def _predict(
    model: Any,
    examples: Sequence[tuple[str, str]],
    src_tok: Any,
    tgt_tok: Any,
    cfg: Config,
    device: str,
) -> list[dict[str, Any]]:
    """Generate beam and greedy translations from the source only."""

    if not examples:
        return []

    # The positional table uses cfg.max_len; keep decoding inside that bound.
    max_len = min(int(cfg.max_decode_len), int(cfg.max_len))
    beam_size = int(cfg.beam_size)
    predictions: list[dict[str, Any]] = []
    for source, reference in examples:
        beam = translate(
            model,
            source,
            src_tok,
            tgt_tok,
            max_len=max_len,
            beam_width=beam_size,
            device=device,
        )
        greedy = translate(
            model,
            source,
            src_tok,
            tgt_tok,
            max_len=max_len,
            beam_width=1,
            device=device,
        )
        predictions.append(
            {
                "source": source,
                "reference": reference,
                "beam": beam,
                "greedy": greedy,
            }
        )
    return predictions


def _last(values: Any, *, default: Any) -> Any:
    if not values:
        return default
    return values[-1]


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


__all__ = [
    "_model_device",
    "_predict",
    "_run_one",
    "_last",
]
