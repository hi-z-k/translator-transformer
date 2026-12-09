"""Central configuration for the English-to-French Transformer.

Every experiment changes a field on :class:`Config`; model and data code read
the config instead of hard-coded values.  The config is frozen so a run cannot
silently mutate its settings.  Use :func:`dataclasses.replace` to derive a
variant::

    variant = replace(base, positional="none")

The special-token ids are fixed by the assignment::

    <PAD> = 0, <UNK> = 1, <SOS> = 2, <EOS> = 3

The order is also the order passed to the tokenizer trainer, which is why the
ids are stable for both vocabularies.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass
from typing import Any

# Fixed special-token ids.  Both the English and the French tokenizer use the
# same ids so batches can share padding conventions.
PAD_ID = 0
UNK_ID = 1
SOS_ID = 2
EOS_ID = 3
SPECIAL_TOKENS: tuple[str, ...] = ("<PAD>", "<UNK>", "<SOS>", "<EOS>")


@dataclass(frozen=True)
class Config:
    """All settings in one place.

    Defaults follow ``SPEC.md`` section 4.  ``epochs`` and ``batch_size`` are
    placeholders that are locked after the baseline timing run; they live here
    so every experiment uses the same budget.
    """

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    dataset_name: str = "Helsinki-NLP/opus_books"
    dataset_config: str = "en-fr"
    dataset_split: str = "train"
    # Optional local JSONL/JSON/CSV/TSV fallback, used for offline runs.
    dataset_path: str | None = None
    source_lang: str = "en"
    target_lang: str = "fr"
    train_pairs: int = 2_000
    heldout_pairs: int = 200
    # Maximum BPE tokens per side, including <SOS> and <EOS>.
    max_len: int = 25
    # Fixed partition seed; never changes between runs.
    split_seed: int = 13
    # How many candidates to collect per final pair.  The length filter drops
    # long sentences, so the pipeline keeps a buffer and then selects the
    # first ``train_pairs`` / ``heldout_pairs`` that fit.
    candidate_multiplier: float = 4.0
    # Streaming shuffle buffer for the HuggingFace dataset.
    stream_shuffle_buffer: int = 10_000

    # ------------------------------------------------------------------
    # Tokenizer
    # ------------------------------------------------------------------
    tokenizer_vocab_size: int = 1_000
    tokenizer_min_frequency: int = 2

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    d_model: int = 32
    n_heads: int = 2
    n_layers: int = 2  # used for both the encoder and the decoder
    d_ff: int = 64
    dropout: float = 0.1
    positional: str = "sinusoidal"

    # ------------------------------------------------------------------
    # Ablations (one-factor experiments; every flag defaults to the full model)
    # ------------------------------------------------------------------
    use_cross_attention: bool = True
    use_causal_mask: bool = True
    use_padding_mask: bool = True
    use_residual: bool = True

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------
    seed: int = 0
    seeds: tuple[int, ...] = (0, 1, 2)
    batch_size: int = 64
    epochs: int = 20
    lr: float = 3e-4
    warmup_steps: int = 200
    optimizer: str = "adam"

    # ------------------------------------------------------------------
    # Decoding
    # ------------------------------------------------------------------
    beam_size: int = 3
    max_decode_len: int = 30

    # ------------------------------------------------------------------
    # Artifacts / runtime
    # ------------------------------------------------------------------
    output_dir: str = "runs"
    device: str | None = None

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------
    def __post_init__(self) -> None:
        if self.train_pairs <= 0:
            raise ValueError("train_pairs must be positive")
        if self.heldout_pairs < 0:
            raise ValueError("heldout_pairs must be non-negative")
        if self.max_len < 2:
            raise ValueError("max_len must be at least 2 for <SOS> and <EOS>")
        if self.tokenizer_vocab_size <= len(SPECIAL_TOKENS):
            raise ValueError("tokenizer_vocab_size must leave room for the special tokens")
        if self.tokenizer_min_frequency < 1:
            raise ValueError("tokenizer_min_frequency must be at least 1")
        if self.n_heads <= 0 or self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if not 0.0 <= self.dropout < 1.0:
            raise ValueError("dropout must be in [0, 1)")
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        if self.epochs <= 0:
            raise ValueError("epochs must be positive")
        if self.beam_size < 1:
            raise ValueError("beam_size must be at least 1")
        if self.candidate_multiplier < 1.0:
            raise ValueError("candidate_multiplier must be at least 1")
        if self.stream_shuffle_buffer < 1:
            raise ValueError("stream_shuffle_buffer must be at least 1")
        if not self.seeds:
            raise ValueError("seeds must not be empty")

    # Convenience aliases so callers can use ``cfg.sos_id`` instead of importing
    # module constants.
    @property
    def pad_id(self) -> int:
        return PAD_ID

    @property
    def unk_id(self) -> int:
        return UNK_ID

    @property
    def sos_id(self) -> int:
        return SOS_ID

    @property
    def eos_id(self) -> int:
        return EOS_ID

    def as_dict(self) -> dict[str, Any]:
        """Return a plain dict, useful for JSON logs and result files."""
        return dataclasses.asdict(self)
