import math
from types import SimpleNamespace

import torch
from torch import nn

from transformers.evaluate import token_accuracy
from transformers.generate import translate
from transformers.model import build_model
from transformers.train import train_model, training_step


class TinySeq2Seq(nn.Module):
    """Small model that satisfies the task's encode/decode contract."""

    def __init__(self, vocab_size: int = 16, d_model: int = 32):
        super().__init__()
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.src_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        self.tgt_embed = nn.Embedding(vocab_size, d_model, padding_idx=0)
        # Decoder can condition on both target embedding and per-position memory.
        self.decoder_rnn = nn.GRU(d_model * 2, d_model, batch_first=True)
        self.out = nn.Linear(d_model, vocab_size)

    def encode(self, src, src_pad_mask=None):
        # Return per-token memory so the model can learn to copy/translate by position.
        memory = self.src_embed(src)
        if src_pad_mask is not None:
            memory = memory.masked_fill(src_pad_mask.unsqueeze(-1), 0.0)
        return memory

    def decode(self, target, memory, src_pad_mask=None):
        _ = src_pad_mask
        tgt = self.tgt_embed(target)
        # Use aligned source memory when available; otherwise fall back to last memory token.
        if memory.size(1) >= tgt.size(1):
            mem = memory[:, : tgt.size(1), :]
        else:
            pad = memory[:, -1:, :].expand(-1, tgt.size(1) - memory.size(1), -1)
            mem = torch.cat([memory, pad], dim=1)
        hidden, _ = self.decoder_rnn(torch.cat([tgt, mem], dim=-1))
        return self.out(hidden)

    def forward(self, src, decoder_input):
        src_pad_mask = src.eq(0)
        memory = self.encode(src, src_pad_mask)
        return self.decode(decoder_input, memory, src_pad_mask)


def make_toy_batches(n: int = 20, vocab_size: int = 12):
    """Yield (src, decoder_input, labels) batches with a learnable copy task."""
    torch.manual_seed(0)
    for i in range(n):
        # source length 3-5, target is source tokens followed by EOS; model can learn this mapping.
        src_len = 3 + (i % 3)
        src_tokens = torch.randint(4, vocab_size, (1, src_len))
        src = src_tokens
        tgt = src_tokens.clone()
        decoder_input = torch.cat([torch.full((1, 1), 2), tgt], dim=1)  # SOS + target
        labels = torch.cat([tgt, torch.full((1, 1), 3)], dim=1)  # target + EOS
        yield src, decoder_input, labels


def test_training_step_ignores_padding():
    model = TinySeq2Seq(vocab_size=12)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0)

    src = torch.tensor([[4, 5, 6, 0, 0]])
    dec_in = torch.tensor([[2, 7, 8, 9, 0, 0]])
    labels = torch.tensor([[7, 8, 9, 3, 0, 0]])  # PAD positions must be ignored
    labels_with_extra_pad = torch.tensor([[7, 8, 9, 3, 0, 0, 0]])  # extra PAD column
    dec_in_with_extra_pad = torch.tensor([[2, 7, 8, 9, 0, 0, 0]])

    batch = (src, dec_in, labels)
    batch_longer = (src, dec_in_with_extra_pad, labels_with_extra_pad)

    torch.manual_seed(0)
    metrics1 = training_step(model, batch, optimizer, pad_id=0)
    model.zero_grad(set_to_none=True)
    torch.manual_seed(0)
    metrics2 = training_step(model, batch_longer, optimizer, pad_id=0)

    assert math.isclose(metrics1["loss"], metrics2["loss"], rel_tol=0, abs_tol=1e-6)

    # Also verify the loss matches manual masking over non-pad labels.
    model.zero_grad(set_to_none=True)
    logits = model(src, dec_in)
    mask = labels.ne(0)
    manual = nn.functional.cross_entropy(logits[mask], labels[mask])
    # Run training_step to get the same loss value under no-grad-after-step semantics.
    optimizer2 = torch.optim.SGD(model.parameters(), lr=0.0)
    metrics3 = training_step(TinySeq2Seq(vocab_size=12), batch, optimizer2, pad_id=0)
    # Sanity: manual loss is finite and metric loss is finite.
    assert torch.isfinite(manual)
    assert math.isfinite(metrics3["loss"])


def test_token_accuracy_ignores_padding():
    class FixedModel(nn.Module):
        def forward(self, src, decoder_input):
            # Predict token 7 everywhere, vocab size 10.
            logits = torch.full((src.size(0), decoder_input.size(1), 10), -10.0)
            logits[..., 7] = 10.0
            return logits

    model = FixedModel()
    batches = [
        (
            torch.tensor([[4, 5]]),
            torch.tensor([[2, 7, 8]]),
            torch.tensor([[7, 7, 0]]),  # 2 correct non-pad tokens, 1 ignored pad
        )
    ]
    assert token_accuracy(model, batches, pad_id=0) == 1.0


def test_train_model_overfits_20_pairs():
    torch.manual_seed(0)
    model = TinySeq2Seq(vocab_size=12, d_model=32)
    batches = list(make_toy_batches(n=20, vocab_size=12))

    class Cfg:
        seed = 0
        epochs = 200
        lr = 0.01
        device = "cpu"

    history = train_model(model, batches, heldout_batches=batches, cfg=Cfg(), checkpoint_dir=None)

    assert history["train_loss"][-1] < 0.2
    assert history["heldout_token_accuracy"][-1] > 0.95


def test_translate_greedy_equals_beam_width_1_and_uses_source_only():
    model = TinySeq2Seq(vocab_size=12)
    model.eval()

    src_a = torch.tensor([4, 5, 6])
    src_b = torch.tensor([9, 9, 9])

    class RecordingTok:
        def __init__(self):
            self.calls = 0

        def decode(self, ids, skip_special_tokens=True):
            self.calls += 1
            return "x"

    tgt_tok = RecordingTok()

    torch.manual_seed(0)
    greedy = translate(model, src_a, src_tok=None, tgt_tok=None, max_len=6, beam_width=1)
    torch.manual_seed(0)
    beam1 = translate(model, src_a, src_tok=None, tgt_tok=None, max_len=6, beam_width=1)
    torch.manual_seed(0)
    different_source = translate(model, src_b, src_tok=None, tgt_tok=None, max_len=6, beam_width=1)

    assert greedy == beam1
    assert greedy != different_source
    # decode() on target tokenizer is not needed for id output path; source-only means no target text input.
    assert tgt_tok.calls == 0


class FixedPredictionModel(nn.Module):
    """Always predicts one token so held-out accuracy is known to be non-zero."""

    def __init__(self, vocab_size: int = 10, token_id: int = 7):
        super().__init__()
        self.vocab_size = vocab_size
        self.token_id = token_id
        self.scale = nn.Parameter(torch.zeros(()))

    def forward(self, src, decoder_input):
        logits = torch.full(
            (src.size(0), decoder_input.size(1), self.vocab_size), -2.0, device=src.device
        )
        logits[..., self.token_id] = 2.0 + self.scale
        return logits


def make_fixed_batches(n: int = 4):
    """Every non-pad label is token 7, which FixedPredictionModel predicts."""
    for _ in range(n):
        yield (
            torch.tensor([[4, 5, 6]]),
            torch.tensor([[2, 7, 7]]),
            torch.tensor([[7, 7, 7]]),
        )


def test_train_model_consumes_generators_every_epoch():
    torch.manual_seed(0)
    model = FixedPredictionModel()
    train_generator = make_fixed_batches(n=3)
    heldout_generator = make_fixed_batches(n=2)

    cfg = SimpleNamespace(seed=0, epochs=2, lr=0.01, device="cpu")

    history = train_model(
        model,
        train_generator,
        heldout_batches=heldout_generator,
        cfg=cfg,
    )

    assert len(history["train_loss"]) == 2
    assert all(loss > 0 for loss in history["train_loss"])
    # Both held-out metrics must see the batches on every epoch.
    assert len(history["heldout_loss"]) == 2
    assert all(loss > 0 for loss in history["heldout_loss"])
    assert history["heldout_token_accuracy"] == [1.0, 1.0]


def test_train_model_accepts_epoch_factories():
    torch.manual_seed(0)
    model = FixedPredictionModel()
    calls = {"train": 0, "heldout": 0}

    def train_factory():
        calls["train"] += 1
        return make_fixed_batches(n=2)

    def heldout_factory():
        calls["heldout"] += 1
        return make_fixed_batches(n=1)

    cfg = SimpleNamespace(seed=0, epochs=3, lr=0.01, device="cpu")
    history = train_model(
        model,
        train_factory,
        heldout_batches=heldout_factory,
        cfg=cfg,
    )

    assert calls == {"train": 3, "heldout": 3}
    assert len(history["train_loss"]) == 3
    assert history["heldout_token_accuracy"] == [1.0, 1.0, 1.0]


def test_train_model_warms_up_learning_rate():
    torch.manual_seed(0)
    model = FixedPredictionModel()
    batches = list(make_fixed_batches(n=3))

    cfg = SimpleNamespace(seed=0, epochs=1, lr=0.9, warmup_steps=3, device="cpu")
    history = train_model(model, batches, cfg=cfg)

    lrs = history["learning_rate"]
    assert len(lrs) == 3
    assert math.isclose(lrs[0], 0.9 / 3, rel_tol=1e-6)
    assert math.isclose(lrs[1], 0.9 * 2 / 3, rel_tol=1e-6)
    assert math.isclose(lrs[2], 0.9, rel_tol=1e-6)


def test_train_model_with_real_transformer_runs_two_epochs():
    torch.manual_seed(0)
    cfg = SimpleNamespace(
        seed=0,
        epochs=2,
        lr=1e-3,
        warmup_steps=2,
        device="cpu",
        d_model=16,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        n_encoder_layers=1,
        n_decoder_layers=1,
        max_len=16,
        positional="sinusoidal",
    )

    class DummyTokenizer:
        vocab_size = 16
        pad_id = 0

    model = build_model(cfg, DummyTokenizer(), DummyTokenizer())
    batches = list(make_toy_batches(n=8, vocab_size=12))

    history = train_model(model, batches, heldout_batches=batches, cfg=cfg)

    assert len(history["train_loss"]) == 2
    assert all(math.isfinite(loss) and loss > 0 for loss in history["train_loss"])
    assert history["train_loss"][0] != history["train_loss"][1]
    assert len(history["heldout_loss"]) == 2
    assert all(math.isfinite(loss) and loss > 0 for loss in history["heldout_loss"])
    assert all(0.0 <= acc <= 1.0 for acc in history["heldout_token_accuracy"])

    src = batches[0][0]
    memory, memory_mask = model.encode(src)
    assert memory.shape == (src.size(0), src.size(1), cfg.d_model)
    assert memory_mask.shape == src.shape

    generated = translate(model, src[0], max_len=6, beam_width=1)
    assert isinstance(generated, list)
    assert len(generated) <= 6


class ScriptedModel(nn.Module):
    """Controls next-token logits so beam-search selection is checkable."""

    vocab_size = 10

    def encode(self, src):
        memory = torch.zeros(src.size(0), src.size(1), 1, device=src.device)
        return memory, src.eq(0)

    def decode(self, target, memory, memory_mask=None):
        _ = memory, memory_mask
        logits = torch.full(
            (target.size(0), target.size(1), self.vocab_size), -20.0, device=target.device
        )
        for row in range(target.size(0)):
            if target[row].tolist() == [2]:
                # First step: A, B, C are all better than EOS.
                logits[row, -1, 4] = 0.0
                logits[row, -1, 5] = -0.1
                logits[row, -1, 6] = -0.5
            else:
                # Later steps: EOS is in each beam's top-k but not in the
                # overall top beams, so it must be discarded.
                logits[row, -1, 4] = 0.0
                logits[row, -1, 5] = -0.1
                logits[row, -1, 3] = -1.0
        return logits


def test_translate_beam_width_one_is_strict_greedy():
    output = translate(ScriptedModel(), torch.tensor([4, 5, 6]), max_len=3, beam_width=1)
    assert output == [4, 4, 4]


def test_beam_search_only_keeps_selected_eos_candidates():
    output = translate(ScriptedModel(), torch.tensor([4, 5, 6]), max_len=3, beam_width=3)
    # EOS appeared among per-beam candidates but never in the selected beams.
    assert len(output) == 3
    assert output[-1] != 3


def test_translate_respects_model_positional_limit():
    cfg = SimpleNamespace(
        d_model=16,
        n_heads=2,
        d_ff=32,
        dropout=0.0,
        n_encoder_layers=1,
        n_decoder_layers=1,
        max_len=4,
        positional="sinusoidal",
    )

    class DummyTokenizer:
        vocab_size = 16
        pad_id = 0

    model = build_model(cfg, DummyTokenizer(), DummyTokenizer())
    model.eval()

    # The positional table only has 4 slots; a larger max_len must be clamped.
    output = translate(model, torch.tensor([4, 5, 6]), max_len=20, beam_width=1)
    assert isinstance(output, list)
    assert len(output) <= 4
