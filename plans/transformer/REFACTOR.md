# Source reorganization

Acceptance: organize model, data, training, experiments, and visualization by responsibility. Keep public imports working for the existing notebook and callers. Keep each file focused on one class or a small group of related functions. Do not change experiment settings or saved results. Verify the full test suite, actual Transformer overfit and greedy equivalence, import cycles, and a small end-to-end run before pushing.

Work: split encoder and decoder blocks, position and attention components; separate data loading from splitting; separate training from batch evaluation; split experiment orchestration from per-run recording and visualization by plot type. Update navigation documentation. Review imports, changed behavior, and test coverage before integration.
