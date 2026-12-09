from __future__ import annotations

import math
from typing import Any

import torch

# Default special-token IDs follow SPEC (PAD=0, SOS=2, EOS=3). Keep local so
# this module is usable before batching.py lands.
PAD_ID = 0
SOS_ID = 2
EOS_ID = 3


def _as_tensor_ids(source: Any, *, device: torch.device) -> torch.Tensor:
    if torch.is_tensor(source):
        ids = source.to(device=device, dtype=torch.long)
    else:
        ids = torch.tensor(list(source), device=device, dtype=torch.long)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    if ids.dim() != 2 or ids.size(0) != 1:
        raise ValueError("source must be a 1D sequence or a batch of one sequence")
    return ids


def _source_text(source: Any) -> str | None:
    if isinstance(source, str):
        return source
    return None


def _encode_source(model: Any, src_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor | None]:
    if hasattr(model, "encode"):
        encoded = model.encode(src_ids)
        if isinstance(encoded, tuple):
            if len(encoded) != 2:
                raise ValueError("model.encode(...) must return (memory, mask)")
            return encoded
        return encoded, src_ids.eq(PAD_ID)

    src_pad_mask = src_ids.eq(PAD_ID)

    # Fallback for a full-model-only implementation.
    if not hasattr(model, "encoder"):
        raise AttributeError("model must provide encode(...) or an encoder attribute")
    src_emb = model.src_embed(src_ids) * math.sqrt(model.d_model)
    if hasattr(model, "src_pos"):
        src_emb = model.src_pos(src_emb)
    memory = model.encoder(src_emb, src_pad_mask)
    return memory, src_pad_mask


def _max_generated_tokens(model: Any, requested: int) -> int:
    """Clamp ``requested`` to the model's positional table size.

    Decoding appends one token per step and feeds the growing sequence back to
    the decoder, so a positional limit of ``L`` permits at most ``L`` generated
    tokens (the input starts at length 1 with ``<SOS>``).
    """
    limit: int | None = None
    for candidate in (
        getattr(model, "positional", None),
        getattr(model, "src_pos", None),
        getattr(model, "tgt_pos", None),
        model,
    ):
        value = getattr(candidate, "max_len", None)
        if isinstance(value, int) and value > 0:
            limit = value if limit is None else min(limit, value)
    if limit is None:
        return requested
    return max(0, min(requested, limit))



def _decode_logits(
    model: Any,
    tgt_ids: torch.Tensor,
    memory: torch.Tensor,
    src_pad_mask: torch.Tensor | None,
) -> torch.Tensor:
    if hasattr(model, "decode"):
        logits = model.decode(tgt_ids, memory, src_pad_mask)
    else:
        if not hasattr(model, "decoder") or not hasattr(model, "output"):
            raise AttributeError("model must provide decode(...) or decoder/output attributes")
        tgt_emb = model.tgt_embed(tgt_ids) * math.sqrt(model.d_model)
        if hasattr(model, "tgt_pos"):
            tgt_emb = model.tgt_pos(tgt_emb)
        hidden = model.decoder(tgt_emb, memory, src_pad_mask=src_pad_mask, tgt_pad_mask=tgt_ids.eq(PAD_ID))
        logits = model.output(hidden)
    if logits.dim() != 3:
        raise ValueError("decoder must return logits with shape (batch, seq, vocab)")
    return logits[:, -1, :]


def _extract_text(source: str, src_tok: Any) -> list[int]:
    if hasattr(src_tok, "encode"):
        encoded = src_tok.encode(source)
        ids = getattr(encoded, "ids", encoded)
        return list(ids)
    if callable(src_tok):
        return list(src_tok(source))
    raise TypeError("src_tok must be callable or provide encode(...)")


def _decode_ids(ids: list[int], tgt_tok: Any) -> str:
    # Remove special/control tokens for readable output.
    cleaned: list[int] = []
    for token_id in ids:
        if token_id in (PAD_ID, SOS_ID, EOS_ID):
            continue
        cleaned.append(int(token_id))
    if hasattr(tgt_tok, "decode"):
        # HuggingFace tokenizers support skip_special_tokens.
        try:
            return tgt_tok.decode(cleaned, skip_special_tokens=True)
        except TypeError:
            return tgt_tok.decode(cleaned)
    if callable(tgt_tok):
        return str(tgt_tok(cleaned))
    return " ".join(str(i) for i in cleaned)


@torch.no_grad()
def translate(
    model: Any,
    source: Any,
    src_tok: Any = None,
    tgt_tok: Any = None,
    *,
    max_len: int = 32,
    beam_width: int = 1,
    length_penalty: float = 1.0,
    device: str | torch.device | None = None,
) -> str | list[int]:
    """Generate a translation from source only.

    `source` may be raw text (when tokenizers are provided) or token IDs.
    Returns decoded text when target tokenizer is provided, else token IDs.
    """
    if beam_width < 1:
        raise ValueError("beam_width must be >= 1")
    if max_len < 1:
        raise ValueError("max_len must be >= 1")

    model_device = device
    if model_device is None:
        try:
            model_device = next(model.parameters()).device
        except StopIteration:
            model_device = torch.device("cpu")
    model_device = torch.device(model_device)

    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()

    raw_text = _source_text(source)
    if raw_text is not None:
        if src_tok is None:
            raise ValueError("src_tok is required when source is text")
        src_ids = _as_tensor_ids(_extract_text(raw_text, src_tok), device=model_device)
    else:
        src_ids = _as_tensor_ids(source, device=model_device)

    memory, src_pad_mask = _encode_source(model, src_ids)

    max_len = _max_generated_tokens(model, max_len)

    def normalized(tokens: list[int], score: float) -> float:
        # Length-normalized score so short sentences do not win by default.
        length = max(1, len(tokens) - 1)
        return score / (length ** length_penalty)

    # Unfinished beams and finished sentences are kept separate. A finished
    # sentence (last token is EOS) leaves the beam.
    beams: list[tuple[list[int], float]] = [([SOS_ID], 0.0)]
    finished: list[tuple[list[int], float]] = []

    for _ in range(max_len):
        candidates: list[tuple[list[int], float]] = []
        for tokens, score in beams:
            tgt = torch.tensor([tokens], device=model_device, dtype=torch.long)
            logits = _decode_logits(model, tgt, memory, src_pad_mask)
            log_probs = torch.log_softmax(logits.squeeze(0), dim=-1)
            topk = min(beam_width, log_probs.numel())
            values, indices = torch.topk(log_probs, k=topk)
            for log_prob, token_id in zip(values.tolist(), indices.tolist()):
                candidates.append((tokens + [int(token_id)], score + float(log_prob)))

        if not candidates:
            break

        # Only the beams actually selected this step can finish; EOS candidates
        # that fall outside the beam are discarded.
        candidates.sort(key=lambda item: normalized(*item), reverse=True)
        selected = candidates[:beam_width]
        beams = []
        for tokens, score in selected:
            if tokens[-1] == EOS_ID:
                finished.append((tokens, score))
            else:
                beams.append((tokens, score))

        if not beams:
            break

    if finished:
        best_tokens, _ = max(finished, key=lambda item: normalized(*item))
    elif beams:
        # No EOS was reached; fall back to the best unfinished beam.
        best_tokens, _ = max(beams, key=lambda item: normalized(*item))
    else:
        best_tokens = [SOS_ID]

    # Return generated tokens excluding SOS.
    result_ids = best_tokens[1:]
    # Trim after EOS if present.
    if EOS_ID in result_ids:
        result_ids = result_ids[: result_ids.index(EOS_ID) + 1]

    if was_training and hasattr(model, "train"):
        model.train()

    if raw_text is not None and tgt_tok is not None:
        return _decode_ids(result_ids, tgt_tok)
    return result_ids


def greedy_decode(*args: Any, **kwargs: Any):
    """Compatibility name: greedy is beam search with width 1."""
    kwargs.setdefault("beam_width", 1)
    return translate(*args, **kwargs)
