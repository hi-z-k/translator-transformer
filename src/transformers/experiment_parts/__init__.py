"""Focused building blocks for the one-factor experiment runner."""

from .definitions import EXPERIMENTS, HYPOTHESES, SUITE
from .runner import run_experiment, run_suite

__all__ = [
    "EXPERIMENTS",
    "HYPOTHESES",
    "SUITE",
    "run_experiment",
    "run_suite",
]
