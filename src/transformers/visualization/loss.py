"""Loss-curve plots for the translation experiments."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from .shared import _pyplot, _save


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
