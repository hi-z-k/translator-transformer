"""Tests for the data pipeline: config, data split, tokenizers and batching."""

from __future__ import annotations

import json
from dataclasses import replace

import pytest
import torch

from transformers.batching import Batch, make_batch, make_batches, pad_sequences, shift_target
from transformers.config import Config, EOS_ID, PAD_ID, SOS_ID, UNK_ID
from transformers.data import load_candidates, load_data, normalize_text, prepare_data
from transformers.tokenizer import encode, train_tokenizer, train_tokenizers, with_specials


class FakeDataset:
    """Small stand-in for a HuggingFace dataset; avoids network calls."""

    def __init__(self, rows):
        self.rows = list(rows)

    def __iter__(self):
        return iter(self.rows)

    def __len__(self):
        return len(self.rows)


def make_rows(n: int = 80) -> list[dict]:
    rows = []
    for i in range(n):
        english = f"the quick brown fox jumps over the lazy dog number {i}"
        french = f"le rapide renard brun saute par dessus le chien paresseux numero {i}"
        rows.append({"translation": {"en": english, "fr": french}})
    return rows


def tiny_cfg(**overrides) -> Config:
    cfg = Config(
        train_pairs=12,
        heldout_pairs=4,
        max_len=25,
        tokenizer_vocab_size=120,
        tokenizer_min_frequency=1,
        split_seed=7,
        candidate_multiplier=1.0,
    )
    return replace(cfg, **overrides)


# ----------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------
def test_config_matches_spec_defaults():
    cfg = Config()
    assert cfg.train_pairs == 2_000
    assert cfg.heldout_pairs == 200
    assert cfg.max_len == 25
    assert cfg.tokenizer_vocab_size == 1_000
    assert cfg.split_seed == 13
    assert cfg.seed == 0
    assert cfg.seeds == (0, 1, 2)
    assert cfg.d_model == 32
    assert cfg.n_heads == 2
    assert cfg.n_layers == 2
    assert cfg.d_ff == 64
    assert cfg.dropout == pytest.approx(0.1)
    assert cfg.beam_size == 3
    assert (PAD_ID, UNK_ID, SOS_ID, EOS_ID) == (0, 1, 2, 3)
    assert (cfg.pad_id, cfg.unk_id, cfg.sos_id, cfg.eos_id) == (0, 1, 2, 3)


def test_config_rejects_invalid_values():
    with pytest.raises(ValueError):
        Config(train_pairs=0)
    with pytest.raises(ValueError):
        Config(max_len=1)
    with pytest.raises(ValueError):
        Config(d_model=32, n_heads=3)
    with pytest.raises(ValueError):
        Config(dropout=1.0)
    with pytest.raises(ValueError):
        Config(beam_size=0)
    with pytest.raises(ValueError):
        Config(candidate_multiplier=0.5)


# ----------------------------------------------------------------------
# Tokenizer
# ----------------------------------------------------------------------
def test_tokenizer_has_fixed_specials_and_adds_sos_eos():
    texts = [f"hello world number {i}" for i in range(40)]
    tok = train_tokenizer(texts, vocab_size=100, min_frequency=1)

    assert tok.token_to_id("<PAD>") == PAD_ID
    assert tok.token_to_id("<UNK>") == UNK_ID
    assert tok.token_to_id("<SOS>") == SOS_ID
    assert tok.token_to_id("<EOS>") == EOS_ID

    ids = encode(tok, "hello world")
    assert ids[0] == SOS_ID
    assert ids[-1] == EOS_ID
    assert len(ids) >= 4
    assert with_specials(ids) == ids


def test_heldout_oov_word_does_not_get_its_own_token():
    train = [(f"the cat number {i}", f"le chat numero {i}") for i in range(20)]
    cfg = tiny_cfg(train_pairs=20, heldout_pairs=1)
    src_tok, tgt_tok = train_tokenizers(train, cfg)

    oov = "zzzzunseenwordzzzz"
    assert src_tok.token_to_id(oov) is None
    assert tgt_tok.token_to_id(oov) is None

    ids = encode(src_tok, f"the {oov}")
    assert all(0 <= token_id < src_tok.get_vocab_size() for token_id in ids)


# ----------------------------------------------------------------------
# Shifting and padding
# ----------------------------------------------------------------------
def test_shift_target_raw_and_wrapped():
    raw = [10, 11, 12]
    dec_in, labels = shift_target(raw)
    assert dec_in == [SOS_ID, 10, 11, 12]
    assert labels == [10, 11, 12, EOS_ID]

    wrapped = [SOS_ID, 10, 11, 12, EOS_ID]
    assert shift_target(wrapped) == (dec_in, labels)


def test_pad_sequences_right_pads_with_pad_id():
    out = pad_sequences([[1, 2, 3], [4]], pad_id=PAD_ID)
    assert out.shape == (2, 3)
    assert out.dtype == torch.long
    assert out.tolist() == [[1, 2, 3], [4, 0, 0]]


def test_make_batches_shifts_and_pads():
    src_tok = train_tokenizer(
        [f"the cat number {i}" for i in range(30)], vocab_size=80, min_frequency=1
    )
    tgt_tok = train_tokenizer(
        [f"le chat numero {i}" for i in range(30)], vocab_size=80, min_frequency=1
    )
    pairs = [("the cat", "le chat"), ("the cat number 2", "le chat numero 2")]

    batches = list(make_batches(pairs, src_tok, tgt_tok, batch_size=2))
    assert len(batches) == 1
    batch = batches[0]

    assert isinstance(batch, Batch)
    assert batch.src.shape[0] == 2
    assert batch.dec_in.shape[0] == 2
    assert batch.labels.shape[0] == 2
    assert batch.dec_in.shape == batch.labels.shape
    assert batch.dec_in[0, 0] == SOS_ID
    assert batch.dec_in[1, 0] == SOS_ID

    source_ids = with_specials(encode(src_tok, pairs[0][0]))
    target_ids = with_specials(encode(tgt_tok, pairs[0][1]))
    assert batch.src[0, : len(source_ids)].tolist() == source_ids
    assert (batch.src[0, len(source_ids) :] == PAD_ID).all()
    assert batch.dec_in[0, : len(target_ids) - 1].tolist() == target_ids[:-1]
    assert batch.labels[0, : len(target_ids) - 1].tolist() == target_ids[1:]
    assert (batch.labels[0, len(target_ids) - 1 :] == PAD_ID).all()

    # The dataclass also unpacks as (src, decoder input, labels).
    src, dec_in, labels = batch
    assert torch.equal(src, batch.src)
    assert torch.equal(dec_in, batch.dec_in)
    assert torch.equal(labels, batch.labels)


def test_make_batches_seed_is_reproducible():
    src_tok = train_tokenizer(
        [f"the cat number {i}" for i in range(30)], vocab_size=80, min_frequency=1
    )
    tgt_tok = train_tokenizer(
        [f"le chat numero {i}" for i in range(30)], vocab_size=80, min_frequency=1
    )
    pairs = [
        ("the cat", "le chat"),
        ("the dog", "le chien"),
        ("the bird", "le oiseau"),
        ("the fish", "le poisson"),
    ]

    first = list(make_batches(pairs, src_tok, tgt_tok, batch_size=2, seed=5))
    second = list(make_batches(pairs, src_tok, tgt_tok, batch_size=2, seed=5))
    assert len(first) == len(second) == 2
    for left, right in zip(first, second):
        assert torch.equal(left.src, right.src)
        assert torch.equal(left.dec_in, right.dec_in)
        assert torch.equal(left.labels, right.labels)


def test_make_batches_rejects_zero_batch_size():
    tok = train_tokenizer(["hello world"] * 5, vocab_size=40, min_frequency=1)
    with pytest.raises(ValueError):
        next(make_batches([("hello", "world")], tok, tok, batch_size=0))


def test_make_batches_skips_over_long_pairs():
    src_tok = train_tokenizer(
        [f"the cat number {i}" for i in range(20)], vocab_size=80, min_frequency=1
    )
    tgt_tok = train_tokenizer(
        [f"le chat numero {i}" for i in range(20)], vocab_size=80, min_frequency=1
    )
    pairs = [
        ("the cat", "le chat"),
        ("the " + "verylong " * 20, "le " + "treslong " * 20),
    ]
    batches = list(make_batches(pairs, src_tok, tgt_tok, batch_size=10, max_len=10))
    assert len(batches) == 1
    assert batches[0].src.shape[0] == 1


def test_make_batch_returns_single_batch():
    tok = train_tokenizer(["hello world"] * 5, vocab_size=40, min_frequency=1)
    batch = make_batch([("hello", "world")], tok, tok)
    assert batch.src.shape[0] == 1


# ----------------------------------------------------------------------
# Loading and splitting
# ----------------------------------------------------------------------
def test_load_data_deduplicates_and_splits():
    rows = make_rows(40) + make_rows(10)  # 10 duplicate rows
    cfg = tiny_cfg(train_pairs=24, heldout_pairs=8)

    train, heldout = load_data(cfg, dataset=FakeDataset(rows))
    assert len(train) == 24
    assert len(heldout) == 8
    assert set(train).isdisjoint(heldout)
    assert len(set(train)) == len(train)
    assert len(set(heldout)) == len(heldout)


def test_split_is_deterministic():
    rows = make_rows(40)
    cfg = tiny_cfg(train_pairs=20, heldout_pairs=5)

    first = load_data(cfg, dataset=FakeDataset(rows))
    second = load_data(cfg, dataset=FakeDataset(rows))
    assert first == second


def test_load_data_accepts_tuple_rows():
    rows = [(f"en {i}", f"fr {i}") for i in range(10)]
    cfg = tiny_cfg(train_pairs=6, heldout_pairs=2)

    train, heldout = load_data(cfg, dataset=rows)
    assert len(train) + len(heldout) == 8


def test_load_candidates_returns_larger_pools():
    rows = make_rows(100)
    cfg = tiny_cfg(train_pairs=10, heldout_pairs=2, candidate_multiplier=3.0)

    train, heldout = load_candidates(cfg, dataset=FakeDataset(rows))
    assert len(train) == 30
    assert len(heldout) == 6
    assert set(train).isdisjoint(heldout)


def test_load_data_reads_local_jsonl(tmp_path):
    path = tmp_path / "pairs.jsonl"
    lines = [
        json.dumps({"translation": {"en": f"en {i}", "fr": f"fr {i}"}})
        for i in range(10)
    ]
    path.write_text("\n".join(lines), encoding="utf-8")

    cfg = tiny_cfg(train_pairs=6, heldout_pairs=2, dataset_path=str(path))
    train, heldout = load_data(cfg)
    assert len(train) == 6
    assert len(heldout) == 2


# ----------------------------------------------------------------------
# Prepared bundle and the length filter
# ----------------------------------------------------------------------
def test_prepare_data_contract():
    rows = make_rows(40)
    cfg = tiny_cfg(train_pairs=16, heldout_pairs=4)

    data = prepare_data(cfg, dataset=FakeDataset(rows))
    assert isinstance(data.train, list)
    assert isinstance(data.heldout, list)
    assert data.src_tok is not None
    assert data.tgt_tok is not None
    assert set(data.train).isdisjoint(data.heldout)

    train, heldout, src_tok, tgt_tok = data
    assert train is data.train
    assert heldout is data.heldout
    assert src_tok is data.src_tok
    assert tgt_tok is data.tgt_tok


def test_prepare_data_trains_tokenizers_on_train_only(monkeypatch):
    rows = make_rows(40)
    cfg = tiny_cfg(train_pairs=16, heldout_pairs=4)
    captured = {}
    real_train_tokenizers = train_tokenizers

    def spy(train, cfg):
        captured["train"] = list(train)
        return real_train_tokenizers(train, cfg)

    monkeypatch.setattr("transformers.data.train_tokenizers", spy)
    data = prepare_data(cfg, dataset=FakeDataset(rows))

    # The tokenizer saw the training candidates, never the held-out split.
    assert set(data.train).issubset(set(captured["train"]))
    assert set(captured["train"]).isdisjoint(data.heldout)


def test_prepare_data_selects_final_counts_from_candidates():
    rows = make_rows(80)
    cfg = tiny_cfg(train_pairs=12, heldout_pairs=4, candidate_multiplier=4.0)

    data = prepare_data(cfg, dataset=FakeDataset(rows))
    assert len(data.train) == 12
    assert len(data.heldout) == 4
    assert set(data.train).isdisjoint(data.heldout)


def test_prepare_data_drops_pairs_longer_than_max_len():
    short_rows = [
        {"translation": {"en": f"a b c {i}", "fr": f"d e f {i}"}} for i in range(30)
    ]
    long_marker = "verylongword"
    long_row = {
        "translation": {
            "en": " ".join([long_marker] * 40),
            "fr": " ".join([long_marker] * 40),
        }
    }
    cfg = tiny_cfg(train_pairs=12, heldout_pairs=4, max_len=8)

    data = prepare_data(cfg, dataset=FakeDataset(short_rows + [long_row]))
    long_pair = (
        normalize_text(long_row["translation"]["en"]),
        normalize_text(long_row["translation"]["fr"]),
    )

    assert long_pair not in data.train
    assert long_pair not in data.heldout
    assert all(
        len(encode(data.src_tok, en)) <= cfg.max_len for en, _ in data.train + data.heldout
    )
    assert all(
        len(encode(data.tgt_tok, fr)) <= cfg.max_len for _, fr in data.train + data.heldout
    )
