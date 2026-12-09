"""Train and use the two Byte-Pair-Encoding tokenizers.

The repo uses the HuggingFace ``tokenizers`` library directly rather than
``transformers``.  Each direction gets its own vocabulary:

* the English tokenizer feeds the encoder,
* the French tokenizer feeds the decoder and the output layer.

Special tokens are always the first four ids, so ``<PAD> = 0``,
``<UNK> = 1``, ``<SOS> = 2`` and ``<EOS> = 3``.  Training data for the
tokenizers must come from the training split only; held-out text is never
passed to :func:`train_tokenizer` or :func:`train_tokenizers`.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from pathlib import Path

from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers

from .config import EOS_ID, SPECIAL_TOKENS, SOS_ID, Config

_SOS = "<SOS>"
_EOS = "<EOS>"
_UNK = "<UNK>"


def train_tokenizer(
    texts: Iterable[str],
    *,
    vocab_size: int = 1_000,
    min_frequency: int = 2,
    special_tokens: Sequence[str] = SPECIAL_TOKENS,
) -> Tokenizer:
    """Train one BPE tokenizer and add ``<SOS>``/``<EOS>`` post-processing.

    ``texts`` must contain only training-split sentences.  The returned
    tokenizer wraps every single sequence in ``<SOS> ... <EOS>``, so
    ``tokenizer.encode(text).ids`` is already a complete decoder sequence.
    """

    corpus = [text for text in texts if text and text.strip()]
    if not corpus:
        raise ValueError("cannot train a tokenizer on an empty corpus")
    if vocab_size <= len(special_tokens):
        raise ValueError("vocab_size must leave room for the special tokens")

    tokenizer = Tokenizer(models.BPE(unk_token=_UNK))
    # Byte-level BPE handles punctuation and accents without a separate
    # normaliser, and its decoder joins sub-word pieces back without inserting
    # spaces inside words.
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tokenizer.decoder = decoders.ByteLevel()

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        min_frequency=min_frequency,
        special_tokens=list(special_tokens),
        show_progress=False,
    )
    tokenizer.train_from_iterator(corpus, trainer=trainer)

    sos_id = tokenizer.token_to_id(_SOS)
    eos_id = tokenizer.token_to_id(_EOS)
    if sos_id is None or eos_id is None:
        raise RuntimeError("BPE trainer did not create <SOS> and <EOS>")

    tokenizer.post_processor = processors.TemplateProcessing(
        single=f"{_SOS} $A {_EOS}",
        special_tokens=[(_SOS, sos_id), (_EOS, eos_id)],
    )
    return tokenizer


def train_tokenizers(
    train: Sequence[tuple[str, str]],
    cfg: Config,
) -> tuple[Tokenizer, Tokenizer]:
    """Train the English and French tokenizers on the training pairs only."""

    if not train:
        raise ValueError("cannot train tokenizers without training pairs")

    english_texts = [source for source, _ in train]
    french_texts = [target for _, target in train]
    src_tok = train_tokenizer(
        english_texts,
        vocab_size=cfg.tokenizer_vocab_size,
        min_frequency=cfg.tokenizer_min_frequency,
    )
    tgt_tok = train_tokenizer(
        french_texts,
        vocab_size=cfg.tokenizer_vocab_size,
        min_frequency=cfg.tokenizer_min_frequency,
    )
    return src_tok, tgt_tok


def encode(tokenizer: Tokenizer, text: str) -> list[int]:
    """Encode one sentence, including the tokenizer's ``<SOS>``/``<EOS>``."""

    return tokenizer.encode(text).ids


def decode(
    tokenizer: Tokenizer,
    ids: Iterable[int],
    *,
    skip_special_tokens: bool = True,
) -> str:
    """Decode ids back to text, skipping specials by default."""

    return tokenizer.decode(list(ids), skip_special_tokens=skip_special_tokens)


def with_specials(
    ids: Iterable[int],
    *,
    sos_id: int = SOS_ID,
    eos_id: int = EOS_ID,
) -> list[int]:
    """Return ``<SOS> + ids + <EOS>``, avoiding duplicate edge specials.

    ``train_tokenizer`` already adds the specials, so this helper is
    idempotent.  It is useful for callers that bring an external tokenizer or
    that pass raw ids to :func:`transformers.batching.shift_target`.
    """

    result = list(ids)
    if not result or result[0] != sos_id:
        result.insert(0, sos_id)
    if result[-1] != eos_id:
        result.append(eos_id)
    return result


def save_tokenizer(tokenizer: Tokenizer, path: str | Path) -> Path:
    """Write a tokenizer to ``path`` (usually ``*.json``)."""

    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    tokenizer.save(str(destination))
    return destination


def load_tokenizer(path: str | Path) -> Tokenizer:
    """Load a tokenizer previously written by :func:`save_tokenizer`."""

    return Tokenizer.from_file(str(path))
