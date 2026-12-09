"""Run controlled one-factor experiments over :class:`transformers.config.Config`.

The suite in ``SPEC.md`` has four configurations:

============  ==========================================
name          change from the baseline
============  ==========================================
``baseline``  no change
``no_pe``     ``positional = "none"``
``one_head``  ``n_heads = 1`` (``d_model`` stays 32)
``ffn128``    ``d_ff = 128``
============  ==========================================

Every experiment is run over several seeds.  Each run gets its own directory
with checkpoints and a JSON record, so a result can be inspected or compared
without re-reading a log::

    from transformers.config import Config
    from transformers.data import prepare_data
    from transformers.experiments import run_experiment, run_suite

    cfg = Config()
    data = prepare_data(cfg)

    baseline = run_experiment(cfg, data, "baseline", seeds=[0, 1, 2])
    suite = run_suite(cfg, data)

The public helpers keep the experiment rules in one place: a variant must
change exactly one ``Config`` field, and the baseline must not pass overrides.
"""

from __future__ import annotations

import copy
import dataclasses
import math
import statistics
import warnings
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from .batching import make_batches
from .config import Config
from .data import prepare_data
from .evaluate import evaluate_loss, token_accuracy
from .generate import translate
from .model import build_model
from .train import train_model
from .utils import Timer, save_json, set_seed


# ----------------------------------------------------------------------
# Experiment definitions
# ----------------------------------------------------------------------
EXPERIMENTS: dict[str, dict[str, Any]] = {
    "baseline": {},
    "no_pe": {"positional": "none"},
    "one_head": {"n_heads": 1},
    "ffn128": {"d_ff": 128},
}
"""The four configurations from SPEC.md, as ``Config`` overrides."""

SUITE: tuple[str, ...] = ("baseline", "no_pe", "one_head", "ffn128")
"""Order used by :func:`run_suite`."""

HYPOTHESES: dict[str, str] = {
    "baseline": (
        "A post-norm Transformer with sinusoidal positions learns a useful "
        "translation signal on the fixed training budget."
    ),
    "no_pe": (
        "Without positional information the model cannot tell word order, so "
        "both training and held-out accuracy should get worse."
    ),
    "one_head": (
        "One head has half the parallel subspaces of the baseline; with a tiny "
        "model it may still fit, but it should be weaker or noisier."
    ),
    "ffn128": (
        "A wider feed-forward layer adds capacity; with only 2,000 pairs it may "
        "fit the training data better without clearly improving held-out accuracy."
    ),
}
"""Working hypotheses, written before the runs as the spec asks."""


# ----------------------------------------------------------------------
# Public entry points
# ----------------------------------------------------------------------
def run_experiment(
    cfg: Config | str,
    data: Any = None,
    name: str | None = None,
    overrides: Mapping[str, Any] | None = None,
    seeds: Sequence[int] | None = None,
    *,
    output_dir: str | Path | None = None,
    num_examples: int = 5,
    make_figures: bool = False,
    attention_examples: int = 3,
) -> dict[str, Any]:
    """Run one configuration over several seeds and save the artifacts.

    Parameters
    ----------
    cfg:
        The baseline configuration.  For convenience the SPEC-style call
        ``run_experiment("no_pe", overrides=..., seeds=...)`` also works and
        uses fresh ``Config`` defaults.
    data:
        A prepared data bundle (``prepare_data(cfg)``).  If omitted, the data
        pipeline runs with ``cfg``.  A four-tuple ``(train, heldout, src_tok,
        tgt_tok)`` and a mapping with those keys are accepted too.
    name:
        Experiment label, used in paths and JSON.  ``baseline`` must not have
        overrides; every other experiment must change exactly one setting.
    overrides:
        ``Config`` fields to change.  When omitted and ``name`` is one of the
        built-in variants, its documented override is used.
    seeds:
        Seeds for initialisation and batching.  Defaults to ``cfg.seeds``.

    Returns
    -------
    dict
        ``{"name", "overrides", "seeds", "runs", "summary", ...}``.  The
        summary stores ``mean``, ``std`` and the raw ``values`` per metric.
    """

    cfg, data, name = _normalise_call(cfg, data, name)
    resolved_overrides = _validate_overrides(cfg, name, overrides)
    resolved_seeds = _resolve_seeds(seeds, cfg)
    train, heldout, src_tok, tgt_tok = _unpack_data(data, cfg)

    variant = _derive_config(cfg, resolved_overrides)
    root = Path(output_dir if output_dir is not None else variant.output_dir)
    experiment_dir = root / _safe_name(name)
    experiment_dir.mkdir(parents=True, exist_ok=True)

    runs: list[dict[str, Any]] = []
    for index, seed in enumerate(resolved_seeds):
        run = _run_one(
            variant=variant,
            name=name,
            overrides=resolved_overrides,
            seed=seed,
            train=train,
            heldout=heldout,
            src_tok=src_tok,
            tgt_tok=tgt_tok,
            experiment_dir=experiment_dir,
            num_examples=num_examples,
            make_figures=make_figures and index == 0,
            attention_examples=attention_examples,
        )
        runs.append(run)

    result: dict[str, Any] = {
        "name": name,
        "overrides": dict(resolved_overrides),
        "hypothesis": HYPOTHESES.get(name, ""),
        "base_settings": _config_dict(cfg),
        "settings": _config_dict(variant),
        "seeds": list(resolved_seeds),
        "runs": runs,
        "summary": _summarise_runs(runs),
        "experiment_dir": str(experiment_dir),
    }

    result_path = experiment_dir / "experiment.json"
    save_json(result_path, result)
    result["result_path"] = str(result_path)

    if make_figures:
        _safe_figures(
            "loss curves",
            lambda: _plot_loss_curves(result, experiment_dir / "figures" / "loss_curves.png"),
        )

    return result


def run_suite(
    cfg: Config | None = None,
    data: Any = None,
    *,
    names: Sequence[str] = SUITE,
    seeds: Sequence[int] | None = None,
    output_dir: str | Path | None = None,
    make_figures: bool = True,
    num_examples: int = 5,
    attention_examples: int = 3,
) -> dict[str, Any]:
    """Run the full baseline / no-PE / one-head / FFN-width suite.

    The returned mapping has the experiment results under ``"experiments"``
    and a compact cross-experiment summary under ``"summary"``.  A combined
    suite JSON and the overview figures are written below ``output_dir``.
    """

    cfg = cfg or Config()
    if data is None:
        data = prepare_data(cfg)

    results: dict[str, dict[str, Any]] = {}
    for name in names:
        results[name] = run_experiment(
            cfg,
            data,
            name,
            overrides=EXPERIMENTS.get(name),
            seeds=seeds,
            output_dir=output_dir,
            num_examples=num_examples,
            make_figures=make_figures,
            attention_examples=attention_examples,
        )

    root = Path(output_dir if output_dir is not None else cfg.output_dir)
    root.mkdir(parents=True, exist_ok=True)
    suite = {
        "seeds": list(seeds if seeds is not None else cfg.seeds),
        "hypotheses": {name: HYPOTHESES.get(name, "") for name in names},
        "experiments": results,
        "summary": {
            name: {
                "overrides": result["overrides"],
                "metrics": result["summary"],
            }
            for name, result in results.items()
        },
        "output_dir": str(root),
    }
    save_json(root / "suite.json", suite)

    if make_figures:
        figures = root / "figures"
        _safe_figures(
            "suite positions",
            lambda: _plot_positions(cfg, figures / "positional_encoding.png"),
        )
        _safe_figures("suite masks", lambda: _plot_masks(cfg, figures / "masks.png"))
        _safe_figures(
            "suite loss curves",
            lambda: _plot_loss_curves(results, figures / "loss_curves.png"),
        )

    return suite


# ----------------------------------------------------------------------
# One run
# ----------------------------------------------------------------------
class _PairBatches:
    """Re-iterable batch source so every epoch sees a fresh shuffled stream."""

    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        src_tok: Any,
        tgt_tok: Any,
        batch_size: int,
        *,
        seed: int | None,
        max_len: int | None,
    ) -> None:
        self.pairs = pairs
        self.src_tok = src_tok
        self.tgt_tok = tgt_tok
        self.batch_size = batch_size
        self.seed = seed
        self.max_len = max_len

    def __iter__(self):
        return make_batches(
            self.pairs,
            self.src_tok,
            self.tgt_tok,
            self.batch_size,
            seed=self.seed,
            max_len=self.max_len,
        )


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


# ----------------------------------------------------------------------
# Validation and small helpers
# ----------------------------------------------------------------------
def _normalise_call(
    cfg: Config | str,
    data: Any,
    name: str | None,
) -> tuple[Config, Any, str]:
    """Support both ``run_experiment(cfg, data, name)`` and ``run_experiment(name)``."""

    if isinstance(cfg, str):
        # SPEC-style shortcut: run_experiment("no_pe", overrides=..., seeds=...)
        shortcut_name = cfg
        cfg = Config()
        if name is None:
            name = shortcut_name
        if isinstance(data, str):
            # run_experiment(cfg, "no_pe") should not treat the name as data.
            data = None
    elif isinstance(data, str) and name is None:
        name = data
        data = None

    if name is None:
        raise TypeError("run_experiment needs an experiment name")
    return cfg, data, str(name)


def _validate_overrides(
    cfg: Config,
    name: str,
    overrides: Mapping[str, Any] | None,
) -> dict[str, Any]:
    """Enforce the one-factor rule from SPEC.md section 6."""

    if overrides is None:
        if name in EXPERIMENTS:
            overrides = EXPERIMENTS[name]
        elif name == "baseline":
            overrides = {}
        else:
            raise ValueError(
                f"unknown experiment {name!r}; pass overrides or use one of "
                f"{', '.join(EXPERIMENTS)}"
            )

    resolved = dict(overrides)
    if name == "baseline" and resolved:
        raise ValueError("baseline must not have overrides")

    if name != "baseline" and len(resolved) != 1:
        raise ValueError(
            f"experiment {name!r} must change exactly one setting, "
            f"got {len(resolved)}: {sorted(resolved)}"
        )

    for key, value in resolved.items():
        if not hasattr(cfg, key):
            raise ValueError(f"unknown Config setting {key!r}")
        if getattr(cfg, key) == value:
            raise ValueError(
                f"override {key}={value!r} does not change the baseline config"
            )

    return resolved


def _resolve_seeds(seeds: Sequence[int] | None, cfg: Config) -> list[int]:
    values = list(cfg.seeds if seeds is None else seeds)
    if not values:
        raise ValueError("seeds must not be empty")
    return [int(seed) for seed in values]


def _unpack_data(data: Any, cfg: Config) -> tuple[
    Sequence[tuple[str, str]],
    Sequence[tuple[str, str]],
    Any,
    Any,
]:
    if data is None:
        data = prepare_data(cfg)

    if isinstance(data, Mapping):
        train = data.get("train", data.get("train_pairs"))
        heldout = data.get("heldout", data.get("heldout_pairs", data.get("val")))
        src_tok = data.get("src_tok", data.get("source_tokenizer"))
        tgt_tok = data.get("tgt_tok", data.get("target_tokenizer"))
    elif isinstance(data, (tuple, list)) and len(data) == 4:
        train, heldout, src_tok, tgt_tok = data
    else:
        train = getattr(data, "train", None)
        heldout = getattr(data, "heldout", None)
        src_tok = getattr(data, "src_tok", None)
        tgt_tok = getattr(data, "tgt_tok", None)

    missing = [
        label
        for label, value in (
            ("train", train),
            ("heldout", heldout),
            ("src_tok", src_tok),
            ("tgt_tok", tgt_tok),
        )
        if value is None
    ]
    if missing:
        raise TypeError(
            "data must provide train, heldout, src_tok and tgt_tok; "
            f"missing {', '.join(missing)}"
        )
    return train, heldout, src_tok, tgt_tok


def _derive_config(cfg: Config, overrides: Mapping[str, Any]) -> Config:
    if dataclasses.is_dataclass(cfg):
        try:
            return dataclasses.replace(cfg, **overrides)
        except TypeError as exc:
            raise ValueError(f"cannot apply overrides {overrides}: {exc}") from exc

    clone = copy.copy(cfg)
    for key, value in overrides.items():
        setattr(clone, key, value)
    return clone


def _config_dict(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "as_dict"):
        return dict(cfg.as_dict())
    if dataclasses.is_dataclass(cfg):
        return dataclasses.asdict(cfg)
    return dict(vars(cfg))


def _safe_name(name: str) -> str:
    cleaned = str(name).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")
    return cleaned or "experiment"


def _last(values: Any, *, default: Any) -> Any:
    if not values:
        return default
    return values[-1]


def _model_device(model: Any) -> torch.device:
    try:
        return next(model.parameters()).device
    except (AttributeError, StopIteration):
        return torch.device("cpu")


def _summarise_runs(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    metrics = (
        "heldout_token_accuracy",
        "heldout_loss",
        "final_train_loss",
        "final_train_token_accuracy",
        "runtime_seconds",
    )
    summary: dict[str, Any] = {}
    for metric in metrics:
        values = [
            float(run[metric])
            for run in runs
            if metric in run and run[metric] is not None and math.isfinite(float(run[metric]))
        ]
        summary[metric] = {
            "mean": statistics.fmean(values) if values else 0.0,
            "std": statistics.stdev(values) if len(values) > 1 else 0.0,
            "values": values,
        }
    return summary


# Figures are optional; a missing plotting dependency must not lose a run.
def _safe_figures(label: str, callback) -> None:
    try:
        callback()
    except Exception as exc:  # pragma: no cover - environment dependent
        warnings.warn(f"could not make {label}: {exc}", RuntimeWarning, stacklevel=2)


def _plot_loss_curves(result: Any, path: Path) -> None:
    from . import viz

    viz.plot_loss_curves(result, path=path)


def _plot_positions(cfg: Config, path: Path) -> None:
    from . import viz

    viz.plot_positional_encoding(cfg=cfg, path=path)


def _plot_masks(cfg: Config, path: Path) -> None:
    from . import viz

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
    from . import viz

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
    "EXPERIMENTS",
    "SUITE",
    "HYPOTHESES",
    "run_experiment",
    "run_suite",
]
