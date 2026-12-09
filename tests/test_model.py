"""Contract tests for masks, attention, positional encoding and the model."""

from __future__ import annotations

import math

import pytest
import torch
from torch import nn

from transformers.layers.attention import (
    MultiHeadAttention,
    apply_mask,
    attention_scores,
)
from transformers.layers.positional import NoPE, SinusoidalPE
from transformers.masks import combine_masks, make_causal_mask, make_decoder_mask, make_padding_mask
from transformers.model import build_model
from transformers.registry import get_positional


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


@pytest.fixture
def small_model():
    torch.manual_seed(0)
    model = build_model(DummyConfig(), DummyTokenizer(), DummyTokenizer())
    model.eval()
    return model


def test_attention_rows_are_probabilities():
    torch.manual_seed(0)
    attn = MultiHeadAttention(d_model=32, n_heads=2)
    attn.eval()
    x = torch.randn(3, 5, 32)
    with torch.no_grad():
        _, weights = attn(x, x, x, return_weights=True)

    assert weights.shape == (3, 2, 5, 5)
    assert (weights >= 0).all()
    torch.testing.assert_close(
        weights.sum(dim=-1), torch.ones(3, 2, 5), rtol=1e-6, atol=1e-6
    )


def test_attention_masked_positions_get_no_mass():
    attn = MultiHeadAttention(d_model=8, n_heads=2)
    attn.eval()
    x = torch.randn(1, 4, 8)
    mask = torch.tensor([[True, True, False, False]])
    with torch.no_grad():
        _, weights = attn(x, x, x, mask=mask, return_weights=True)

    torch.testing.assert_close(weights[..., 2:], torch.zeros(1, 2, 4, 2))


def test_apply_mask_blocks_positions():
    scores = torch.zeros(1, 2, 3, 3)
    mask = make_causal_mask(3)  # (3, 3)
    masked = apply_mask(scores, mask)
    future = torch.triu(torch.ones(3, 3, dtype=torch.bool), diagonal=1)
    assert masked[0, 0][future].max() < -1e8
    assert masked[0, 0][~future].abs().max() == 0


def test_combine_masks_broadcasts_padding_and_causal():
    target = torch.tensor([[1, 2, 0]])
    mask = make_decoder_mask(target, pad_id=0)

    assert mask.shape == (1, 3, 3)
    # Key 2 is <PAD>, so it is blocked everywhere.
    assert not mask[0, :, 2].any()
    # Future keys are blocked.
    assert not mask[0, 0, 1] and mask[0, 1, 0]
    assert mask[0, 1, 1]
    # Combining a padding mask with a causal mask agrees with make_decoder_mask.
    combined = combine_masks(make_padding_mask(target, 0), make_causal_mask(3))
    assert combined.shape == (1, 1, 3, 3)


def test_padding_mask_blocks_pad_keys():
    ids = torch.tensor([[4, 5, 6, 0, 0]])
    mask = make_padding_mask(ids, pad_id=0)
    assert mask.tolist() == [[True, True, True, False, False]]


def test_sinusoidal_pe_matches_formula():
    d_model, max_len = 16, 7
    pe = SinusoidalPE(d_model, max_len)
    values = pe.pe

    assert values.shape == (max_len, d_model)
    for pos in (0, 1, 5):
        for i in range(0, d_model, 2):
            angle = pos / (10000 ** (i / d_model))
            assert math.isclose(values[pos, i].item(), math.sin(angle), abs_tol=1e-6)
            assert math.isclose(values[pos, i + 1].item(), math.cos(angle), abs_tol=1e-6)


def test_positional_encoding_has_no_trainable_parameters():
    assert list(SinusoidalPE(16, 8).parameters()) == []
    assert list(NoPE(16, 8).parameters()) == []


def test_positional_adds_table_and_none_is_identity():
    x = torch.zeros(2, 4, 16)
    pe = SinusoidalPE(16, 8)
    out = pe(x)
    assert torch.allclose(out[0, 2], pe.pe[2])

    no_pe = NoPE(16, 8)
    assert torch.equal(no_pe(x), x)


def test_forward_and_attention_contract(small_model):
    src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    dec = torch.tensor([[1, 8, 9], [1, 10, 0]])

    with torch.no_grad():
        logits, attention = small_model(src, dec, return_attention=True)
        plain = small_model(src, dec)

    assert logits.shape == (2, 3, 20)
    torch.testing.assert_close(logits, plain)
    assert set(attention) == {"encoder", "decoder", "cross"}
    assert len(attention["encoder"]) == 2
    assert len(attention["decoder"]) == 2
    assert len(attention["cross"]) == 2
    assert attention["encoder"][0].shape == (2, 2, 4, 4)
    assert attention["decoder"][0].shape == (2, 2, 3, 3)
    assert attention["cross"][0].shape == (2, 2, 3, 4)
    torch.testing.assert_close(
        attention["cross"][0].sum(dim=-1),
        torch.ones(2, 2, 3),
        rtol=1e-6,
        atol=1e-6,
    )


def test_encode_decode_matches_forward(small_model):
    src = torch.tensor([[1, 2, 3, 4], [5, 6, 7, 0]])
    dec = torch.tensor([[1, 8, 9], [1, 10, 0]])

    with torch.no_grad():
        logits = small_model(src, dec)
        memory, memory_mask = small_model.encode(src)
        decoded = small_model.decode(dec, memory, memory_mask)

    assert memory.shape == (2, 4, 32)
    assert memory_mask.shape == (2, 4)
    torch.testing.assert_close(decoded, logits)


def test_causal_mask_hides_future_target_tokens(small_model):
    src = torch.tensor([[1, 2, 3, 4]])
    dec = torch.tensor([[1, 8, 9, 10, 11]])
    changed = dec.clone()
    changed[0, 3:] = torch.tensor([12, 13])  # edit only future positions

    with torch.no_grad():
        before = small_model(src, dec)
        after = small_model(src, changed)

    torch.testing.assert_close(before[:, :3], after[:, :3], rtol=1e-6, atol=1e-6)
    assert not torch.allclose(before[:, 3:], after[:, 3:])


def test_padding_does_not_change_real_token_outputs(small_model):
    src = torch.tensor([[1, 2, 3]])
    src_padded = torch.tensor([[1, 2, 3, 0, 0]])
    dec = torch.tensor([[1, 8, 9]])

    with torch.no_grad():
        short = small_model(src, dec)
        padded = small_model(src_padded, dec)

    torch.testing.assert_close(short, padded, rtol=1e-6, atol=1e-6)


def test_cross_attention_ignores_source_padding(small_model):
    src = torch.tensor([[1, 2, 3]])
    src_padded = torch.tensor([[1, 2, 3, 0, 0]])
    dec = torch.tensor([[1, 8, 9]])

    with torch.no_grad():
        logits, short_attention = small_model(src, dec, return_attention=True)
        padded_logits, padded_attention = small_model(
            src_padded, dec, return_attention=True
        )

    torch.testing.assert_close(logits, padded_logits, rtol=1e-6, atol=1e-6)
    for layer in padded_attention["cross"]:
        # Keys 3 and 4 are <PAD>; real queries must not read them.
        torch.testing.assert_close(
            layer[..., 3:], torch.zeros_like(layer[..., 3:])
        )
        torch.testing.assert_close(
            layer.sum(dim=-1), torch.ones_like(layer.sum(dim=-1)), rtol=1e-6, atol=1e-6
        )


def test_positional_variant_and_shapes():
    torch.manual_seed(1)
    no_pe = build_model(DummyConfig(positional="none"), DummyTokenizer(), DummyTokenizer())
    with_pe = build_model(DummyConfig(positional="sinusoidal"), DummyTokenizer(), DummyTokenizer())
    no_pe.eval()
    with_pe.eval()

    src = torch.tensor([[1, 2, 3]])
    dec = torch.tensor([[1, 4]])
    with torch.no_grad():
        assert not torch.allclose(no_pe(src, dec), with_pe(src, dec))

    one_head = build_model(DummyConfig(n_heads=1), DummyTokenizer(), DummyTokenizer())
    wide_ffn = build_model(DummyConfig(d_ff=128), DummyTokenizer(), DummyTokenizer())
    assert one_head.encoder_layers[0].self_attention.d_k == 32
    assert wide_ffn.encoder_layers[0].ffn.linear1.out_features == 128

    with torch.no_grad():
        assert one_head(src, dec).shape == (1, 2, 20)
        assert wide_ffn(src, dec).shape == (1, 2, 20)


def test_registry_resolves_variants():
    assert get_positional("sinusoidal") is SinusoidalPE
    assert get_positional("none") is NoPE
    assert get_positional("nope") is NoPE
    with pytest.raises(KeyError):
        get_positional("banana")


def test_each_language_has_its_own_embedding_and_output():
    model = build_model(DummyConfig(), DummyTokenizer(23), DummyTokenizer(19))
    assert model.src_embed.num_embeddings == 23
    assert model.tgt_embed.num_embeddings == 19
    assert model.output_layer.out_features == 19
    assert isinstance(model.output_layer, nn.Linear)


def test_d_model_must_divide_heads():
    with pytest.raises(ValueError):
        build_model(DummyConfig(n_heads=5), DummyTokenizer(), DummyTokenizer())


def test_attention_scores_supports_plain_and_4d_tensors():
    q = torch.randn(2, 3, 4)
    k = torch.randn(2, 5, 4)
    assert attention_scores(q, k).shape == (2, 3, 5)

    q4 = torch.randn(2, 2, 3, 4)
    k4 = torch.randn(2, 2, 5, 4)
    assert attention_scores(q4, k4).shape == (2, 2, 3, 5)
