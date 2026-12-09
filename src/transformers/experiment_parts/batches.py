"""Re-iterable batch sources so every epoch sees a fresh shuffled stream."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from ..batching import make_batches


class _PairBatches:
    """Re-iterable batch source so every epoch sees a fresh shuffled stream."""

    def __init__(
        self,
        pairs: Sequence[tuple[str, str]],
        src_tok: Any,
        tgt_tok: Any,
        batch_size: int,
        *,
        seed: int | None,
        max_len: int | None,
    ) -> None:
        self.pairs = pairs
        self.src_tok = src_tok
        self.tgt_tok = tgt_tok
        self.batch_size = batch_size
        self.seed = seed
        self.max_len = max_len

    def __iter__(self):
        return make_batches(
            self.pairs,
            self.src_tok,
            self.tgt_tok,
            self.batch_size,
            seed=self.seed,
            max_len=self.max_len,
        )


__all__ = [
    "_PairBatches",
]
