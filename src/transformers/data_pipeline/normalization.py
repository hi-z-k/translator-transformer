"""Text normalisation for source and target strings."""

from __future__ import annotations

from typing import Any


def normalize_text(text: Any) -> str:
    """Strip and collapse whitespace; keep casing and punctuation."""

    return " ".join(str(text).strip().split())


def normalize_pair(source: Any, target: Any) -> tuple[str, str]:
    """Return the normalised ``(source, target)`` pair."""

    return normalize_text(source), normalize_text(target)
