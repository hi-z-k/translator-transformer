"""Normalise experiment calls and enforce the one-factor rule from SPEC.md."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..config import Config

from .definitions import EXPERIMENTS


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


def _safe_name(name: str) -> str:
    cleaned = str(name).strip().replace(" ", "_").replace("/", "_").replace("\\", "_")
    return cleaned or "experiment"


__all__ = [
    "_normalise_call",
    "_resolve_seeds",
    "_safe_name",
    "_validate_overrides",
]
