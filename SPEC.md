# Small Transformer for English→French: Build Spec

This file is the spec for the repo and the notebook. Build the repo first, then the notebook on top of it.

## 1. Goal

Build and train a small post-norm encoder–decoder Transformer in PyTorch that translates short English sentences to French (OPUS Books). Run controlled experiments on it. Finish within about 4 hours.

Graded on: correctness, reasoning, reproducibility, investigation. Good translations are not required. A "no difference" result is a valid result.

## 2. How the pieces fit

- **GitHub repo** holds all the real code: data, tokenizer, model, masks, training, generation, evaluation, experiments, visualization.
- **Notebook** (`notebooks/main.ipynb`, runs on Colab) shows the main ideas step by step and leaves the plumbing to the repo. It clones the repo and calls it, one step per cell, like assembling a jigsaw. It is not a one-line-per-section notebook, and it is not a notebook with every line of code written out.
- Every notebook cell must read like pseudocode but be real Python that runs. Short verb-style function names, a one-line comment in plain words above each cell.

**The rule for what goes where.** If you would have to explain it in the presentation, the steps are visible in the notebook. If it is setup, bookkeeping or plotting, it lives in the repo.

Visible in the notebook (a few lines each, built from small repo helpers):
- The attention math on one tiny example: scores, divide by sqrt(d_k), apply mask, softmax, weighted sum. Print the shapes and the weights.
- Building the padding mask and the causal mask, and printing them.
- Making the decoder input and the label from one sentence (the shift by one).
- One training step: forward, loss that ignores padding, backward, optimizer step.
- The generation loop for one sentence with greedy decoding (start token, predict, append, repeat until the end token), then the same sentence with beam search, to show the difference.
- Reading the results table and the heatmaps.

Hidden in the repo:
- Downloading the dataset, dedup, split, length filter.
- Training the BPE tokenizer.
- Batching and padding.
- The full model classes (encoder, decoder, blocks).
- The full training loop with logging, timing and checkpoints.
- Running an experiment over several seeds.
- The plotting code.

The step-by-step cells call the same small functions the model classes use (`attention_scores`, `apply_mask`, `make_causal_mask`, and so on). They are not a second copy, so the demo in the notebook can't drift away from the real model.

Example of the cell style:

```python
# 1. get the data and learn the vocabulary (train text only)
train, heldout = load_data(cfg)
src_tok, tgt_tok = train_tokenizers(train, cfg)

# 2. attention on a tiny example, one step at a time
q, k, v = tiny_example()
scores  = attention_scores(q, k)          # Q times K transposed
scores  = scores / sqrt(d_k)              # scale
scores  = apply_mask(scores, causal_mask(n))
weights = softmax(scores)                 # each row sums to 1
output  = weights @ v

# 3. the decoder input and the label for one sentence
dec_in, label = shift_target(target_ids)

# 4. build the model and take one training step
model = build_model(cfg, src_tok, tgt_tok)
loss  = training_step(model, batch)       # forward, loss ignoring PAD, backward, update

# 5. full training run
history = train_model(model, train, heldout, cfg)

# 6. generate with no correct prefix
for sentence in heldout[:5]:
    print(translate(model, sentence, src_tok, tgt_tok))

# 7. the experiments
results = run_experiment("no_pe", overrides={"positional": "none"}, seeds=[0, 1, 2])
```

## 3. Repo layout

```
transformer-mt/
  README.md
  requirements.txt
  src/tmt/
    config.py          # one Config dataclass, all settings in one place
    data.py            # load OPUS Books, dedup, split, length filter
    tokenizer.py       # train two BPE tokenizers (English, French), special tokens, encode/decode
    batching.py        # pad, make decoder input and target (shifted by one)
    masks.py           # padding mask, causal mask, combine
    registry.py        # name -> class lookups so parts can be swapped
    layers/
      positional.py    # SinusoidalPE, NoPE
      attention.py     # small step helpers (attention_scores, apply_mask),
                       # scaled_dot_product_attention, MultiHeadAttention
      ffn.py           # position-wise feed-forward
      blocks.py        # EncoderBlock, DecoderBlock (post-norm)
    model.py           # Transformer, built from Config
    train.py           # training loop, loss that skips padding, checkpoints
    generate.py        # beam search (greedy = beam width 1), no correct prefix given
    evaluate.py        # token accuracy (padding excluded), example outputs
    experiments.py     # run one experiment over several seeds
    viz.py             # heatmaps and plots
    viz_manim.py       # optional, only if time is left
    utils.py           # set_seed, device, timing, saving results
  tests/
  notebooks/main.ipynb
```

## 4. Settings (defaults in `Config`)

| Setting | Value |
|---|---|
| Train pairs | 2,000 (final number locked after timing the baseline, see section 9) |
| Held-out pairs | 200 |
| Max sentence length | 25 BPE tokens, longer pairs dropped |
| Tokenizers | Two HF `tokenizers` BPE tokenizers, one for English and one for French, about 1,000 tokens each, trained on train data only |
| Special tokens | `<PAD>`, `<UNK>`, `<SOS>`, `<EOS>` |
| Layers | 2 encoder, 2 decoder |
| d_model | 32 |
| Heads | 2 |
| d_ff | 64 |
| Dropout | 0.1 |
| Optimizer | Adam with warmup |
| Epochs | one fixed number, same for every run |
| Seeds | 0, 1, 2 (they change init and shuffling only) |
| Split seed | fixed, never changes between runs |
| Decoding | beam search, beam width 3, length-normalized score (greedy is beam width 1) |

Data rules:
- Remove duplicate pairs inside train and between train and held-out.
- The vocabulary and the BPE merges are learned from train data only. Held-out words that were not seen become `<UNK>` or get split into pieces.
- Two separate vocabularies. The encoder uses the English embedding table. The decoder uses the French embedding table. The output layer has the size of the French vocabulary.

## 5. What to implement by hand

Standard `nn.Linear`, `nn.Embedding`, `nn.LayerNorm`, `nn.Dropout` and the optimizer are allowed. Do not use `nn.MultiheadAttention` or `nn.Transformer`.

- Sinusoidal positional encoding, built once from the formula, no trainable weights, added to the embeddings.
- Embeddings multiplied by sqrt(d_model).
- Scaled dot-product attention: scores divided by sqrt(d_k), where d_k = d_model / heads. Masked positions set to a very negative number before softmax.
- Multi-head attention: split into heads, attend, merge, final linear layer. Must be able to return its attention weights.
- Position-wise feed-forward: Linear, ReLU, Linear.
- Encoder block: self-attention, add and norm, feed-forward, add and norm (post-norm).
- Decoder block: masked self-attention, add and norm, cross-attention over encoder output, add and norm, feed-forward, add and norm.
- Masks: padding mask for source and target, causal mask for decoder self-attention, combined where needed. Use one convention everywhere (True = may attend) and write it in `masks.py`.
- Shifted targets: decoder input is `<SOS> + target`, label is `target + <EOS>`.
- Loss: cross-entropy that ignores `<PAD>`.
- Generation: start from `<SOS>`, feed back the model's own predictions, stop at `<EOS>` or max length. Beam search keeps the 3 best partial sentences at each step. A partial sentence is scored by the sum of its token log-probabilities divided by its length, so short sentences do not win by default. A finished sentence (it reached `<EOS>`) leaves the beam. The best finished sentence is the answer. One function does both: beam width 1 gives greedy decoding.

## 6. Swapping parts (this is what the experiments need)

Everything the experiments change is a setting in `Config`, picked by name through `registry.py`. No experiment should need editing model code.

| Experiment | Change |
|---|---|
| No positional encoding | `positional = "none"` (uses `NoPE`, which adds nothing) |
| 1 head vs 2 heads | `n_heads = 1`, d_model stays 32 |
| FFN width | `d_ff = 128` instead of 64 |

Rules:
- `run_experiment(name, overrides, seeds)` starts from the baseline config and applies the overrides.
- It must check that the overrides change exactly one setting, and stop with an error if not. This enforces "change only that factor".
- To add a new variant later, add a class, register it under a name, set that name in the config. Nothing else changes.

## 7. Experiments

Four configs, each run with 3 seeds, results averaged:

1. baseline
2. no positional encoding
3. 1 head
4. d_ff = 128

That is 12 runs. The baseline's d_ff of 64 is the narrow side of the FFN comparison, so it is not run twice.

For each experiment, write the hypothesis in your own words before running it. Keep the data split, training budget and evaluation the same across runs.

Record for every run: settings, seed, device, runtime, final train loss, held-out token accuracy (padding excluded), a few generated translations, and any problems seen.

Final report per experiment: hypothesis, table (mean and spread over 3 seeds), what happened, why you think it happened, limits.

## 8. Visualization

First choice, always done: heatmaps in `viz.py`.
- Encoder self-attention, decoder self-attention, and cross-attention for a few generated sentences, per layer and per head.
- Plot of the positional encoding matrix.
- Picture of the padding mask and the causal mask.
- Loss curves for the runs.

Only after everything else works: one short Manim scene in `viz_manim.py`, shown in the notebook with the `%%manim` cell magic. Candidate scenes: how dividing by sqrt(d_k) keeps softmax from saturating, or one attention step with the Q, K, V matrices. Manim is a pre-rendered video, not a live view, and its install on Colab is slow and can break. If it fails, skip it and keep the heatmaps.

## 9. Order of work and time (4 hours)

| Step | Time |
|---|---|
| Repo skeleton, config, data, dedup, split | 25 min |
| BPE tokenizer, special tokens | 20 min |
| Attention, masks, blocks, model | 60 min |
| Training loop, shifted targets, loss, greedy and beam generation | 45 min |
| Tests (section 10) | 15 min |
| Time one baseline run, then lock train size and epoch count | 10 min |
| 12 experiment runs (about 40–50 min, runs while you write) | 45 min |
| Heatmaps | 15 min |
| Notebook assembly and write-up | 30 min |
| Spare | 0 min |

The rows add up to more than 4 hours (about 4 h 15 min) because the 12 runs go on in the background while you write the notebook and the write-up. The real time is about 4 hours with no spare. If you fall behind, drop the Manim scene first, then the heatmaps for decoder self-attention.
Important: decide the data size and epoch count once, after timing the baseline. Do not change them between runs.

## 10. Tests (run before the experiments)

- Attention weights are non-negative and each row sums to 1.
- Causal mask: changing a future token does not change the output at earlier positions.
- Padding: adding extra `<PAD>` tokens does not change the output on real tokens.
- Positional encoding values match the formula at a few positions, and it has no trainable parameters.
- Loss ignores `<PAD>` positions.
- No pair appears in both train and held-out.
- A held-out word that is not in train does not get its own token.
- Model overfits 20 pairs to near-zero loss (sanity check that training works).
- Generation does not read the target sentence.
- Beam width 1 gives the same output as a plain greedy loop.

## 11. Reproducibility

- `set_seed` covers Python, NumPy and PyTorch.
- GPU if present, CPU otherwise. Device name and total runtime are logged for each run.
- Checkpoints saved per run, results saved as JSON.
- Notebook has saved outputs, and the Colab link has access enabled. The repo is public, pinned by commit or tag in the notebook's clone cell.
- If GPU time was limited or the data was reduced, say so in the notebook.

## 12. Presentation (20 minutes)

Cover: preprocessing and BPE, the masks (show the picture), shifted targets, how generation works, why post-norm and the sqrt scalings, the experiment table, mistakes made and how they were found. Have the heatmaps ready for questions.

## 13. Assumptions to confirm

- Beam search with width 3, length-normalized score. Dropout 0.1, Adam with warmup, 25-token cap.
- Heatmaps are the visualization. Manim is a bonus.
