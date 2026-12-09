# Small Transformer (English -> French)

This repository contains a small post-norm encoder-decoder Transformer for English-to-French translation (OPUS Books). The code lives in `src/transformers/`. The notebook shows the main ideas step by step and calls the repo code.

## What is in this repo

- `SPEC.md` - project specification (data, model, experiments, rules).
- `notebooks/main.ipynb` - main notebook (Kaggle/Colab). It explains attention, masks, shift, one training step, generation, and experiments.
- `src/transformers/` - implementation code:
  - `config.py` - `Config` dataclass (all settings).
  - `data.py` - load/dedup/split/filter data (`prepare_data`, `load_data`).
  - `tokenizer.py` - train/load BPE tokenizers (`train_tokenizers`, `encode`, `decode`).
  - `batching.py` - padding and shifted targets (`shift_target`, `make_batch`, `make_batches`).
  - `masks.py` - padding/causal/decoder masks.
  - `layers/` - attention steps, positional encoding, FFN, encoder/decoder blocks.
  - `model.py` - `Transformer` and `build_model`.
  - `train.py` - `training_step` and `train_model`.
  - `generate.py` - `translate` / greedy+beam generation (source only).
  - `evaluate.py` - token accuracy and loss (padding ignored).
  - `utils.py` - seed/device/checkpoint helpers.
- `tests/` - tests.
- `plans/transformer/` - planning notes (`PLAN.md`, `TASKS.md`, `REVIEW.md`).
- `docs/adr/` - architecture decisions.

Planned by SPEC but may be added in later revisions:
- `src/transformers/experiments.py` (`run_experiment` / experiment suite)
- `src/transformers/viz.py` and optional `src/transformers/viz_manim.py`
- `requirements.txt` (current dependencies are in `pyproject.toml`)

## Setup

Requires Python 3.10+.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"
```

Dependencies are declared in `pyproject.toml` (`torch`, `tokenizers`, `datasets`, `matplotlib`).

## Run tests

```bash
PYTHONPATH=src pytest -q
```

## Run the notebook (Kaggle / Colab)

1. Open `notebooks/main.ipynb` in Kaggle or Google Colab.
2. Set environment variables before a real run:
   - `REPO_URL` - GitHub repo URL
   - `CODE_REVISION` - pinned Git commit SHA (set by lead for final report)
3. Run cells in order.

The notebook clones/checks out the repo revision when `REPO_URL`/`CODE_REVISION` are set. For local runs, it uses the current working repo.

## Notebook behavior

The notebook is designed to be real and runnable:
- Uses real repo functions (`attention_scores`, `apply_mask`, masks, `shift_target`, `training_step`, `translate`, etc.).
- Shows visible math/steps for attention, masks, shift, one training step, and generation.
- Runs a small smoke training pass by default (fast).
- Includes experiment/results/plot cells that use real outputs.
- Does **not** fabricate experiment outputs. If `transformers.experiments` or `transformers.viz` is missing in the checked-out revision, those cells print a clear message and the next action.

## Experiments (expected API)

The SPEC/plans expect:

```python
results = run_experiment(cfg, data, name, overrides, seeds)
```

with fixed split/budget and one-factor overrides:
- baseline
- `no_pe` (`positional="none"`)
- `one_head` (`n_heads=1`)
- `ffn_128` (`d_ff=128`)

Each config should run with 3 seeds and report mean/spread.

## Reproducibility notes

- Fixed split seed in config; do not reuse held-out pairs in train.
- Tokenizers are trained on train candidates only.
- Loss/accuracy ignore `<PAD>`.
- Generation uses source only (no correct target prefix).
- For final results, pin `CODE_REVISION` to a commit SHA and record device/runtime/config/seeds.

## Known current status

This revision contains the core data/model/train/generate code and the notebook/README deliverables. `transformers.experiments` and `transformers.viz` may be missing depending on revision; the notebook includes clear placeholders and guards for those modules.
