"""Skill-name normalization shared by resume-extractor and jd-parser.

Both sides MUST use this module and data/aliases.json, otherwise "sklearn" in a
resume and "scikit-learn" in a JD will not line up during matching.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

ALIASES_PATH = Path(__file__).resolve().parents[1] / "data" / "aliases.json"


def _key(name: str) -> str:
    # Case-insensitive, ignore surrounding punctuation and repeated spaces.
    return re.sub(r"\s+", " ", name.strip().strip(".,;:()").lower())


class Normalizer:
    def __init__(self, path: Path = ALIASES_PATH):
        data = json.loads(Path(path).read_text())
        self.version: str = data["version"]
        self._lookup: dict[str, str] = {}
        for canonical, aliases in data["skills"].items():
            for name in [canonical, *aliases]:
                self._lookup[_key(name)] = canonical
        self.unmapped: set[str] = set()

    def canonical(self, raw: str) -> str:
        """Canonical name for a raw skill. Unknown names fall back to their lowercase form and are recorded."""
        k = _key(raw)
        if k in self._lookup:
            return self._lookup[k]
        self.unmapped.add(raw)
        return k

    def skill(self, raw: str) -> dict:
        return {"raw": raw, "canonical": self.canonical(raw)}
