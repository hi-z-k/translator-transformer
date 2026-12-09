"""Turn raw dataset rows into deduplicated candidate pairs and split them."""

from __future__ import annotations

import math
import random
import warnings
from collections.abc import Mapping
from typing import Any

from ..config import Config
from .normalization import normalize_pair
from .sources import _iter_raw_rows


def _extract_pair(row: Any, cfg: Config) -> tuple[Any, Any]:
    """Pull ``(source, target)`` out of the shapes OPUS Books may use."""

    if isinstance(row, Mapping):
        translation = row.get("translation")
        if isinstance(translation, Mapping):
            return translation.get(cfg.source_lang), translation.get(cfg.target_lang)
        if isinstance(translation, (list, tuple)) and len(translation) >= 2:
            return translation[0], translation[1]
        # Flat rows: en/fr, source/target, or arbitrary language columns.
        source = row.get(cfg.source_lang, row.get("source", row.get("src")))
        target = row.get(cfg.target_lang, row.get("target", row.get("tgt")))
        if source is None or target is None:
            raise KeyError(f"row has no {cfg.source_lang!r}/{cfg.target_lang!r} fields")
        return source, target

    if isinstance(row, (list, tuple)) and len(row) >= 2:
        return row[0], row[1]

    raise TypeError(f"unsupported dataset row type: {type(row)!r}")


def load_candidates(
    cfg: Config,
    dataset: Any | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return ``(train_candidates, heldout_candidates)`` after a fixed split.

    The pools are larger than the final counts: ``train_pairs`` and
    ``heldout_pairs`` are multiplied by ``cfg.candidate_multiplier`` so the
    tokenizer can be fitted before the 25-token filter and enough short pairs
    remain.  :func:`prepare_data` selects the final counts.

    ``dataset`` is an injection point for tests and offline notebooks.  It may
    be any iterable of rows in a supported shape.  When omitted, the function
    streams OPUS Books or reads ``cfg.dataset_path``.
    """

    train_pool = max(cfg.train_pairs, math.ceil(cfg.train_pairs * cfg.candidate_multiplier))
    heldout_pool = max(cfg.heldout_pairs, math.ceil(cfg.heldout_pairs * cfg.candidate_multiplier))
    needed = train_pool + heldout_pool

    unique: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()

    try:
        for row in _iter_raw_rows(cfg, dataset):
            try:
                source, target = _extract_pair(row, cfg)
            except (KeyError, TypeError, ValueError):
                continue
            pair = normalize_pair(source, target)
            if not pair[0] or not pair[1] or pair in seen:
                continue
            seen.add(pair)
            unique.append(pair)
            if len(unique) >= needed:
                break
    except Exception as exc:  # streaming datasets can fail at end-of-file
        warnings.warn(f"stopped reading the dataset early: {exc}", RuntimeWarning, stacklevel=2)

    if len(unique) < needed:
        warnings.warn(
            f"only {len(unique)} unique pairs available; requested {needed} candidates",
            RuntimeWarning,
            stacklevel=2,
        )

    # Fixed split seed: the partition is identical in every experiment.
    rng = random.Random(cfg.split_seed)
    rng.shuffle(unique)
    heldout_candidates = unique[:heldout_pool]
    train_candidates = unique[heldout_pool : heldout_pool + train_pool]
    return train_candidates, heldout_candidates


def load_data(
    cfg: Config,
    dataset: Any | None = None,
) -> tuple[list[tuple[str, str]], list[tuple[str, str]]]:
    """Return the fixed ``(train, heldout)`` split with the requested counts.

    This is the simple view used by the notebook.  The tokenizers and the
    25-token filter live in :func:`prepare_data`, which keeps a larger
    candidate pool so the final counts survive filtering.
    """

    train_candidates, heldout_candidates = load_candidates(cfg, dataset)
    return (
        train_candidates[: cfg.train_pairs],
        heldout_candidates[: cfg.heldout_pairs],
    )
