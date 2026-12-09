"""Load OPUS Books, deduplicate pairs, split, and prepare the data bundle.

The high-level entry point is :func:`prepare_data`::

    data = prepare_data(cfg)
    train, heldout = data.train, data.heldout
    src_tok, tgt_tok = data.src_tok, data.tgt_tok

The lower-level pieces are kept separate so the notebook can show them::

    train, heldout = load_data(cfg)          # exact, unfiltered split
    src_tok, tgt_tok = train_tokenizers(train, cfg)

For the training bundle use :func:`prepare_data`: it keeps a larger candidate
pool (``candidate_multiplier`` times the final counts), fits the tokenizers on
training candidates only, applies the 25-token filter, and returns the first
``train_pairs`` / ``heldout_pairs`` that fit.

Data rules from ``SPEC.md``:

* duplicates are removed globally, before the split;
* the split is fixed by ``cfg.split_seed`` and never changes between runs;
* both tokenizers are fitted on the training split only;
* pairs longer than ``cfg.max_len`` BPE tokens (including ``<SOS>`` and
  ``<EOS>``) are dropped after tokenization.
"""

from __future__ import annotations

import csv
import json
import math
import random
import warnings
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path
from typing import Any, NamedTuple

from tokenizers import Tokenizer

from .config import Config
from .tokenizer import encode, train_tokenizers


class PreparedData(NamedTuple):
    """Everything the model and the training loop need from the data layer.

    A named tuple supports both ``data.train`` and::

        train, heldout, src_tok, tgt_tok = prepare_data(cfg)
    """

    train: list[tuple[str, str]]
    heldout: list[tuple[str, str]]
    src_tok: Tokenizer
    tgt_tok: Tokenizer


# ----------------------------------------------------------------------
# Text normalisation and row extraction
# ----------------------------------------------------------------------
def normalize_text(text: Any) -> str:
    """Strip and collapse whitespace; keep casing and punctuation."""

    return " ".join(str(text).strip().split())


def normalize_pair(source: Any, target: Any) -> tuple[str, str]:
    return normalize_text(source), normalize_text(target)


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


# ----------------------------------------------------------------------
# Local file fallback
# ----------------------------------------------------------------------
def _read_local_dataset(path: str | Path) -> Iterator[Any]:
    """Read a local JSONL/JSON/CSV/TSV file instead of downloading OPUS."""

    source = Path(path)
    suffix = source.suffix.lower()
    if suffix == ".jsonl":
        for line in source.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                yield json.loads(line)
        return

    if suffix == ".json":
        payload = json.loads(source.read_text(encoding="utf-8"))
        if isinstance(payload, Mapping):
            if all(isinstance(value, (list, tuple)) for value in payload.values()):
                length = len(next(iter(payload.values())))
                for index in range(length):
                    yield {key: value[index] for key, value in payload.items()}
            else:
                yield payload
            return
        yield from payload
        return

    if suffix in {".csv", ".tsv"}:
        delimiter = "," if suffix == ".csv" else "\t"
        with source.open(encoding="utf-8", newline="") as handle:
            yield from csv.DictReader(handle, delimiter=delimiter)
        return

    raise ValueError(f"unsupported local dataset file: {source}")


def _iter_raw_rows(cfg: Config, dataset: Any | None) -> Iterator[Any]:
    """Yield raw dataset rows from an injected object, a file, or the hub."""

    if dataset is not None:
        if isinstance(dataset, Mapping):
            translation = dataset.get("translation")
            if isinstance(translation, Mapping):
                yield dataset
                return
            if all(isinstance(value, (list, tuple)) for value in dataset.values()):
                length = len(next(iter(dataset.values())))
                for index in range(length):
                    yield {key: value[index] for key, value in dataset.items()}
                return
            yield dataset
            return
        yield from dataset
        return

    if cfg.dataset_path:
        yield from _read_local_dataset(cfg.dataset_path)
        return

    # Imported lazily so unit tests and offline use do not need ``datasets``.
    # Read the published Parquet directly. The datasets package imports the
    # separate Hugging Face transformers library, which shares our package name.
    import pyarrow.parquet as parquet
    from huggingface_hub import hf_hub_download

    filename = f"{cfg.dataset_config}/{cfg.dataset_split}-00000-of-00001.parquet"
    path = hf_hub_download(repo_id=cfg.dataset_name, filename=filename, repo_type="dataset")
    rows = parquet.read_table(path).to_pylist()
    random.Random(cfg.split_seed).shuffle(rows)
    yield from rows


# ----------------------------------------------------------------------
# Load, deduplicate, split
# ----------------------------------------------------------------------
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


# ----------------------------------------------------------------------
# Length filter and prepared bundle
# ----------------------------------------------------------------------
def fits_length(
    pair: tuple[str, str],
    src_tok: Tokenizer,
    tgt_tok: Tokenizer,
    max_len: int,
) -> bool:
    """True when both sides fit ``max_len`` tokens, specials included."""

    source, target = pair
    return len(encode(src_tok, source)) <= max_len and len(encode(tgt_tok, target)) <= max_len


def filter_by_length(
    pairs: Iterable[tuple[str, str]],
    src_tok: Tokenizer,
    tgt_tok: Tokenizer,
    max_len: int,
) -> list[tuple[str, str]]:
    return [pair for pair in pairs if fits_length(pair, src_tok, tgt_tok, max_len)]


def prepare_data(cfg: Config, dataset: Any | None = None) -> PreparedData:
    """Run the whole data pipeline and return the training bundle.

    Steps: load candidates, normalise, deduplicate, split with
    ``cfg.split_seed``, fit both tokenizers on the training candidates only,
    drop over-long pairs, then take the first ``cfg.train_pairs`` and
    ``cfg.heldout_pairs`` that fit.  The tokenizers therefore see a superset of
    the final training pairs and never see held-out text.
    """

    train_candidates, heldout_candidates = load_candidates(cfg, dataset)
    if not train_candidates:
        raise ValueError("no training candidates available; check the dataset or split")

    src_tok, tgt_tok = train_tokenizers(train_candidates, cfg)
    train_kept = filter_by_length(train_candidates, src_tok, tgt_tok, cfg.max_len)
    heldout_kept = filter_by_length(heldout_candidates, src_tok, tgt_tok, cfg.max_len)

    if not train_kept:
        raise ValueError("every training pair was longer than cfg.max_len")

    if len(train_kept) < cfg.train_pairs:
        warnings.warn(
            f"length filter kept {len(train_kept)} of {cfg.train_pairs} training pairs",
            RuntimeWarning,
            stacklevel=2,
        )
    if len(heldout_kept) < cfg.heldout_pairs:
        warnings.warn(
            f"length filter kept {len(heldout_kept)} of {cfg.heldout_pairs} held-out pairs",
            RuntimeWarning,
            stacklevel=2,
        )

    train = train_kept[: cfg.train_pairs]
    heldout = heldout_kept[: cfg.heldout_pairs]

    # Defensive: the split is already disjoint, but filtering must not create
    # an overlap if a caller passes a custom split.
    train_set = set(train)
    heldout = [pair for pair in heldout if pair not in train_set]

    return PreparedData(
        train=train,
        heldout=heldout,
        src_tok=src_tok,
        tgt_tok=tgt_tok,
    )
