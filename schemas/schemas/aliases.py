"""Shared skill spelling aliases for JD parsing and resume extraction."""

from models import Skill


ALIAS_VERSION = "aliases-v0.1"
ALIASES = {
    "sklearn": "scikit-learn",  # Already used in examples/resume_profile.json.
}


def normalize_skill(raw: str) -> Skill:
    """Preserve source text; normalize only spelling, never inferred ability."""
    name = raw.strip().lower()
    if not name:
        raise ValueError("Skill name must not be blank")
    return Skill(raw=raw, canonical=ALIASES.get(name, name))
