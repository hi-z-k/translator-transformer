# Transformer plan

Use the decisions in SPEC.md. Produce an importable PyTorch package, verify its contracts, time a baseline pilot, then lock the budget and run all 12 configurations and seeds. Use a separate small Kaggle smoke version before the full notebook. Submit an executed notebook with a pinned code revision and no smoke path.

Acceptance: 2,000 unique training pairs and 200 unique held-out pairs if the pilot budget allows, two training-only BPE vocabularies, post-norm attention and blocks written by hand, all section 10 tests, source-only predictions, checkpoints, metrics and figures. Record the device, timings, experiment limitations, and any reduction explicitly.
