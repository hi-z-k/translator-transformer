"""Aggregate per-run metrics into mean and spread summaries."""

from __future__ import annotations

import math
import statistics
from collections.abc import Mapping, Sequence
from typing import Any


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


__all__ = [
    "_summarise_runs",
]
