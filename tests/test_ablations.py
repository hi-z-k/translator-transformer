"""Focused tests for the one-factor ablation variants and their defaults."""

from __future__ import annotations

import dataclasses

import pytest
import torch

from transformers.config import Config
from transformers.experiment_parts.definitions import EXPERIMENTS, HYPOTHESES, SUITE
from transformers.experiment_parts.validation import _validate_overrides
from transformers.generate import translate
from transformers.model import build_model


class DummyTokenizer:
    """Only what ``build_model`` needs from a tokenizer."""

    def __init__(self, vocab_size: int = 20, pad_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.pad_id = pad_id


class DummyConfig:
    def __init__(self, **overrides):
        self.d_model = 32
        self.n_heads = 2
        self.d_ff = 64
        self.dropout = 0.1
        self.n_encoder_layers = 2
        self.n_decoder_layers = 2
        self.max_len = 25
        self.positional = "sinusoidal"
        for key, value in overrides.items():
            setattr(self, key, value)


def _build_model(**overrides):
    torch.manual_seed(0)
    model = build_model(DummyConfig(**overrides), DummyTokenizer(), DummyTokenizer())
    model.eval()
    return model


@pytest.fixture
def baseline_model():
    return _build_model()


@pytest.fixture
def no_cross_model():
    return _build_model(use_cross_attention=False)


@pytest.fixture
def no_causal_model():
    return _build_model(use_causal_mask=False)


@pytest.fixture
def no_padding_model():
    return _build_model(use_padding_mask=False)


@pytest.fixture
def no_residual_model():
    return _build_model(use_residual=False)


# ----------------------------------------------------------------------
# Defaults: every ablation flag is on unless overridden
# ----------------------------------------------------------------------
def test_ablation_flags_default_to_enabled():
    cfg = Config()
    assert cfg.use_cross_attention is True
    assert cfg.use_causal_mask is True
    assert cfg.use_padding_mask is True
    assert cfg.use_residual is True

    derived = dataclasses.replace(cfg, use_cross_attention=False)
    assert derived.use_cross_attention is False
    assert cfg.use_cross_attention is True


def test_built_models_default_to_full_model(baseline_model):
    assert baseline_model.use_cross_attention is True
    assert baseline_model.use_causal_mask is True
    assert baseline_model.use_padding_mask is True
    assert baseline_model.use_residual is True
    for layer in baseline_model.encoder_layers:
        assert layer.use_residual is True
    for layer in baseline_model.decoder_layers:
        assert layer.use_cross_attention is True
        assert layer.use_causal_mask is True
        assert layer.use_residual is True


# ----------------------------------------------------------------------
# Registered one-factor experiments
# ----------------------------------------------------------------------
@pytest.mark.parametrize(
    ("name", "flag"),
    [
        ("no_cross", "use_cross_attention"),
        ("no_causal", "use_causal_mask"),
        ("no_padding", "use_padding_mask"),
        ("no_residual", "use_residual"),
    ],
)
def test_ablation_experiments_are_single_factor_overrides(name: str, flag: str):
    overrides = EXPERIMENTS[name]
    assert list(overrides) == [flag]
    assert overrides[flag] is False
    assert _validate_overrides(Config(), name, None) == overrides


def test_baseline_has_no_overrides_and_unknown_experiments_fail():
    assert EXPERIMENTS["baseline"] == {}
    with pytest.raises(ValueError):
        _validate_overrides(Config(), "no_such_experiment", None)


# ----------------------------------------------------------------------
# no_cross: cross attention removed, attention bookkeeping stays plottable
# ----------------------------------------------------------------------
def test_no_cross_attention_returns_zero_cross_weights(no_cross_model, baseline_model):
    src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    dec = torch.tensor([[1, 8, 9], [1, 10, 0]])

    with torch.no_grad():
        logits, attention = no_cross_model(src, dec, return_attention=True)
        plain = no_cross_model(src, dec)

    assert logits.shape == plain.shape
    assert set(attention) == {"encoder", "decoder", "cross"}
    for cross_layer in attention["cross"]:
        assert cross_layer.shape == (2, 2, 3, 4)
        torch.testing.assert_close(cross_layer, torch.zeros_like(cross_layer))
    for dec_layer in attention["decoder"]:
        torch.testing.assert_close(
            dec_layer.sum(dim=-1),
            torch.ones(2, 2, 3),
            rtol=1e-6,
            atol=1e-6,
        )


def test_no_cross_attention_changes_logits(no_cross_model, baseline_model):
    src = torch.tensor([[1, 2, 3, 4]])
    dec = torch.tensor([[1, 8, 9]])

    with torch.no_grad():
        no_cross_logits = no_cross_model(src, dec)
        baseline_logits = baseline_model(src, dec)

    assert not torch.allclose(no_cross_logits, baseline_logits)


def test_no_cross_attention_encode_decode_matches_forward(no_cross_model):
    src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    dec = torch.tensor([[1, 8, 9], [1, 10, 0]])

    with torch.no_grad():
        logits = no_cross_model(src, dec)
        memory, memory_mask = no_cross_model.encode(src)
        decoded = no_cross_model.decode(dec, memory, memory_mask)

    torch.testing.assert_close(decoded, logits)


# ----------------------------------------------------------------------
# no_causal: decoder self-attention may see future tokens
# ----------------------------------------------------------------------
def test_no_causal_mask_allows_future_target_tokens(no_causal_model):
    src = torch.tensor([[1, 2, 3, 4]])
    dec = torch.tensor([[1, 8, 9, 10]])
    changed = dec.clone()
    changed[0, 3:] = torch.tensor([12])

    with torch.no_grad():
        before = no_causal_model(src, dec)
        after = no_causal_model(src, changed)

    # Without the causal mask the earlier positions are affected by the future one.
    assert not torch.allclose(before[:, :3], after[:, :3])


def test_baseline_decoder_still_blocks_future_tokens(baseline_model):
    src = torch.tensor([[1, 2, 3, 4]])
    dec = torch.tensor([[1, 8, 9, 10]])
    changed = dec.clone()
    changed[0, 3:] = torch.tensor([12])

    with torch.no_grad():
        before = baseline_model(src, dec)
        after = baseline_model(src, changed)

    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=1e-6, atol=1e-6)


# ----------------------------------------------------------------------
# no_padding: source padding no longer masked
# ----------------------------------------------------------------------
def test_no_padding_mask_lets_padding_influence_output(no_padding_model):
    src = torch.tensor([[1, 2, 3]])
    src_padded = torch.tensor([[1, 2, 3, 0, 0]])
    dec = torch.tensor([[1, 8, 9]])

    with torch.no_grad():
        unpadded = no_padding_model(src, dec)
        padded = no_padding_model(src_padded, dec)

    assert not torch.allclose(unpadded, padded)


def test_no_padding_mask_returns_none_source_mask(no_padding_model):
    src = torch.tensor([[1, 2, 3, 0, 0]])

    with torch.no_grad():
        memory, src_mask = no_padding_model.encode(src)

    assert src_mask is None
    assert memory.shape == (1, 5, 32)


# ----------------------------------------------------------------------
# no_residual: sublayer additions are skipped
# ----------------------------------------------------------------------
def test_no_residual_connection_skips_additions(no_residual_model, baseline_model):
    src = torch.tensor([[1, 2, 3, 4]])
    dec = torch.tensor([[1, 8, 9]])

    with torch.no_grad():
        logits = no_residual_model(src, dec)
        baseline_logits = baseline_model(src, dec)

    assert logits.shape == baseline_logits.shape
    assert not torch.allclose(logits, baseline_logits)


# ----------------------------------------------------------------------
# Generation follows the ablation flags
# ----------------------------------------------------------------------
def test_generation_works_without_causal_mask(no_causal_model):
    source = torch.tensor([[1, 2, 3]])
    generated = translate(no_causal_model, source, max_len=4, beam_width=1)

    assert isinstance(generated, list)
    assert len(generated) <= 4


def test_generation_works_without_cross_attention(no_cross_model):
    source = torch.tensor([[1, 2, 3]])
    generated = translate(no_cross_model, source, max_len=4, beam_width=1)

    assert isinstance(generated, list)
    assert len(generated) <= 4


def test_generation_works_without_padding_mask(no_padding_model):
    source = torch.tensor([[1, 2, 0, 0]])

    generated = translate(no_padding_model, source, max_len=3, beam_width=1)

    assert isinstance(generated, list)
    assert len(generated) <= 3


# ----------------------------------------------------------------------
# The suite knows about the new variants
# ----------------------------------------------------------------------
def test_suite_includes_the_ablation_variants():
    for name in ("no_cross", "no_causal", "no_padding", "no_residual"):
        assert name in SUITE
        assert name in EXPERIMENTS
        assert name in HYPOTHESES
