"""The prepared training bundle returned by the data pipeline."""

from __future__ import annotations

from typing import NamedTuple

from tokenizers import Tokenizer


class PreparedData(NamedTuple):
    """Everything the model and the training loop need from the data layer.

    A named tuple supports both ``data.train`` and::

        train, heldout, src_tok, tgt_tok = prepare_data(cfg)
    """

    train: list[tuple[str, str]]
    heldout: list[tuple[str, str]]
    src_tok: Tokenizer
    tgt_tok: Tokenizer
