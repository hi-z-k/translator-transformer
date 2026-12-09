"""Length filter for tokenized source/target pairs."""

from __future__ import annotations

from collections.abc import Iterable

from tokenizers import Tokenizer

from ..tokenizer import encode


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
