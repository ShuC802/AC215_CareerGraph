"""Adapt the shared skill normalizer to the JD parser's Pydantic model."""

import sys
from pathlib import Path

from models import Skill


# Keep direct CLI execution working from the existing nested schema directory.
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from shared.normalize import Normalizer

_normalizer = Normalizer()
ALIAS_VERSION = _normalizer.version


def is_known_skill(raw: str) -> bool:
    return _normalizer.is_known(raw)


def normalize_skill(raw: str) -> Skill:
    """Preserve source text; normalize only spelling, never inferred ability."""
    return Skill(**_normalizer.skill(raw))
