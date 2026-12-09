"""Public experiment entry points: run one experiment or the whole suite."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from ..config import Config
from ..data import prepare_data
from ..utils import save_json

from .definitions import EXPERIMENTS, HYPOTHESES, SUITE
from .figures import _plot_loss_curves, _plot_masks, _plot_positions, _safe_figures
from .results import _summarise_runs
from .run import _run_one
from .data import _unpack_data
from .validation import (
    _normalise_call,
    _resolve_seeds,
    _safe_name,
    _validate_overrides,
)
from .variants import _config_dict, _derive_config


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


__all__ = [
    "run_experiment",
    "run_suite",
]
