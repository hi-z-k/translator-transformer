"""Run controlled one-factor experiments over :class:`transformers.config.Config`.

The suite in ``SPEC.md`` has four configurations:

===========  ==========================================
name          change from the baseline
===========  ==========================================
``baseline``  no change
``no_pe``     ``positional = "none"``
``one_head``  ``n_heads = 1`` (``d_model`` stays 32)
``ffn128``    ``d_ff = 128``
===========  ==========================================

Every experiment is run over several seeds.  Each run gets its own directory
with checkpoints and a JSON record, so a result can be inspected or compared
without re-reading a log::

    from transformers.config import Config
    from transformers.data import prepare_data
    from transformers.experiments import run_experiment, run_suite

    cfg = Config()
    data = prepare_data(cfg)

    baseline = run_experiment(cfg, data, "baseline", seeds=[0, 1, 2])
    suite = run_suite(cfg, data)

The public helpers keep the experiment rules in one place: a variant must
change exactly one ``Config`` field, and the baseline must not pass overrides.
"""

from .experiment_parts import (
    EXPERIMENTS,
    HYPOTHESES,
    SUITE,
    run_experiment,
    run_suite,
)

__all__ = [
    "EXPERIMENTS",
    "SUITE",
    "HYPOTHESES",
    "run_experiment",
    "run_suite",
]
