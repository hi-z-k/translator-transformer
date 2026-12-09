"""Derive a :class:`Config` variant from the baseline and one-factor overrides."""

from __future__ import annotations

import copy
import dataclasses
from collections.abc import Mapping
from typing import Any

from ..config import Config


def _derive_config(cfg: Config, overrides: Mapping[str, Any]) -> Config:
    if dataclasses.is_dataclass(cfg):
        try:
            return dataclasses.replace(cfg, **overrides)
        except TypeError as exc:
            raise ValueError(f"cannot apply overrides {overrides}: {exc}") from exc

    clone = copy.copy(cfg)
    for key, value in overrides.items():
        setattr(clone, key, value)
    return clone


def _config_dict(cfg: Any) -> dict[str, Any]:
    if hasattr(cfg, "as_dict"):
        return dict(cfg.as_dict())
    if dataclasses.is_dataclass(cfg):
        return dataclasses.asdict(cfg)
    return dict(vars(cfg))


__all__ = [
    "_config_dict",
    "_derive_config",
]
