"""Skill-name normalization shared by resume extraction and JD parsing.

Adapted from Shu's shared helper; data/aliases.json records table provenance.
Original skill text is retained separately from its canonical spelling.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ALIASES_PATH = Path(__file__).resolve().parents[1] / "data" / "aliases.json"


def _key(name: str) -> str:
    # Punctuation can identify a skill: .NET, C++, and C# must stay distinct.
    return re.sub(r"\s+", " ", name.strip().lower())


class Normalizer:
    def __init__(self, path: Path = ALIASES_PATH):
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        self.version: str = data["version"]
        self._lookup: dict[str, str] = {}
        for canonical, aliases in data["skills"].items():
            for name in [canonical, *aliases]:
                self._lookup[_key(name)] = canonical
        self.unmapped: set[str] = set()

    def is_known(self, raw: str) -> bool:
        return _key(raw) in self._lookup

    def canonical(self, raw: str) -> str:
        """Normalize spelling and record unknown names without inferring ability."""
        key = _key(raw)
        if not key:
            raise ValueError("Skill name must not be blank")
        if key in self._lookup:
            return self._lookup[key]
        self.unmapped.add(raw)
        return key

    def skill(self, raw: str) -> dict:
        return {"raw": raw, "canonical": self.canonical(raw)}
