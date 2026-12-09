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

import warnings
from typing import Any

from .config import Config
from .data_pipeline.filtering import filter_by_length, fits_length
from .data_pipeline.loading import _extract_pair, load_candidates, load_data
from .data_pipeline.normalization import normalize_pair, normalize_text
from .data_pipeline.prepared import PreparedData
from .data_pipeline.sources import _iter_raw_rows, _read_local_dataset
from .tokenizer import encode, train_tokenizers

__all__ = [
    "PreparedData",
    "encode",
    "filter_by_length",
    "fits_length",
    "load_candidates",
    "load_data",
    "_extract_pair",
    "_iter_raw_rows",
    "_read_local_dataset",
    "normalize_pair",
    "normalize_text",
    "prepare_data",
    "train_tokenizers",
]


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
