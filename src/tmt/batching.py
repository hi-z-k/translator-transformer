"""Pad pairs and build shifted decoder inputs and labels.

``shift_target`` implements the one-token shift from the notebook:

* decoder input = ``<SOS> + target``
* label         = ``target + <EOS>``

``make_batches`` applies the shift, pads every side on the right with
``<PAD> = 0``, and yields tensors of shape ``(batch, time)``.  Padding labels
are ``<PAD>`` so the training loss can ignore them.
"""

from __future__ import annotations

import random
from collections.abc import Iterable, Iterator, Sequence
from typing import NamedTuple

import torch
from tokenizers import Tokenizer

from .config import EOS_ID, PAD_ID, SOS_ID
from .tokenizer import encode, with_specials


class Batch(NamedTuple):
    """One padded batch: ``(src, decoder_input, labels)``.

    A named tuple keeps attribute access and tuple unpacking::

        batch = next(make_batches(...))
        src, dec_in, labels = batch

        for src, dec_in, labels in make_batches(...):
            ...
    """

    src: torch.Tensor
    dec_in: torch.Tensor
    labels: torch.Tensor


def shift_target(ids: Iterable[int]) -> tuple[list[int], list[int]]:
    """Return ``(decoder_input, labels)`` for one target sequence.

    Accepts either raw target ids or an already-wrapped ``<SOS> ... <EOS>``
    sequence.  A leading ``<SOS>`` and a trailing ``<EOS>`` are removed first,
    so the function is idempotent.
    """

    tokens = list(ids)
    if tokens and tokens[0] == SOS_ID:
        tokens = tokens[1:]
    if tokens and tokens[-1] == EOS_ID:
        tokens = tokens[:-1]

    decoder_input = [SOS_ID, *tokens]
    labels = [*tokens, EOS_ID]
    return decoder_input, labels


def pad_sequences(
    sequences: Sequence[Sequence[int]],
    *,
    pad_id: int = PAD_ID,
) -> torch.Tensor:
    """Right-pad a list of id sequences into a ``(batch, max_len)`` tensor."""

    rows = [list(sequence) for sequence in sequences]
    if not rows:
        raise ValueError("cannot pad an empty batch")
    width = max(len(row) for row in rows)
    padded = torch.full((len(rows), width), pad_id, dtype=torch.long)
    for index, row in enumerate(rows):
        if row:
            padded[index, : len(row)] = torch.tensor(row, dtype=torch.long)
    return padded


def _encode_with_specials(tokenizer: Tokenizer, text: str) -> list[int]:
    return with_specials(encode(tokenizer, text))


def make_batches(
    pairs: Iterable[tuple[str, str]],
    src_tok: Tokenizer,
    tgt_tok: Tokenizer,
    batch_size: int,
    seed: int | None = None,
    *,
    max_len: int | None = None,
) -> Iterator[Batch]:
    """Yield padded ``(src, decoder_input, labels)`` batches.

    Parameters
    ----------
    pairs:
        ``(english, french)`` sentence pairs.  They should already come from
        ``prepare_data`` so over-long pairs have been removed.
    batch_size:
        Number of pairs per batch.
    seed:
        When given, pairs are shuffled deterministically before batching.
        ``None`` keeps the caller's order.
    max_len:
        Optional safety filter.  Pairs whose encoded source or target exceeds
        this many tokens (specials included) are skipped.
    """

    if batch_size <= 0:
        raise ValueError("batch_size must be positive")

    rows = list(pairs)
    if seed is not None:
        random.Random(seed).shuffle(rows)

    encoded: list[tuple[list[int], list[int], list[int]]] = []
    for source, target in rows:
        src_ids = _encode_with_specials(src_tok, source)
        tgt_ids = _encode_with_specials(tgt_tok, target)
        if max_len is not None and (len(src_ids) > max_len or len(tgt_ids) > max_len):
            continue
        dec_in, labels = shift_target(tgt_ids)
        encoded.append((src_ids, dec_in, labels))

    for start in range(0, len(encoded), batch_size):
        chunk = encoded[start : start + batch_size]
        yield Batch(
            src=pad_sequences([row[0] for row in chunk]),
            dec_in=pad_sequences([row[1] for row in chunk]),
            labels=pad_sequences([row[2] for row in chunk]),
        )


def make_batch(
    pairs: Iterable[tuple[str, str]],
    src_tok: Tokenizer,
    tgt_tok: Tokenizer,
    *,
    max_len: int | None = None,
) -> Batch:
    """Build a single batch from all ``pairs`` (handy in the notebook)."""

    rows = list(pairs)
    if not rows:
        raise ValueError("cannot build a batch from zero pairs")
    return next(make_batches(rows, src_tok, tgt_tok, batch_size=len(rows), max_len=max_len))
