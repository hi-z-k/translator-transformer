"""Unpack the data bundles an experiment accepts."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

from ..config import Config
from ..data import prepare_data


def _unpack_data(
    data: Any,
    cfg: Config,
) -> tuple[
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


__all__ = [
    "_unpack_data",
]
