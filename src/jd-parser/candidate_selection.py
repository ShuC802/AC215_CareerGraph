"""Validate classifier scores against every nonempty JD source line."""
from __future__ import annotations

import math
from pathlib import Path

from clause_router import _BULLET

ALIASES = Path(__file__).resolve().parents[2] / "data" / "aliases.json"


def validate_predictions(description: str, predictions: dict) -> dict[int, float]:
    """Validate full source coverage without applying any selection policy."""
    expected = {i: _BULLET.sub("", raw.strip()).strip()
                for i, raw in enumerate(description.splitlines(), 1)
                if _BULLET.sub("", raw.strip()).strip()}
    if not isinstance(predictions, dict) or not isinstance(predictions.get("lines"), list):
        raise ValueError("Expected the classifier response with a lines array")
    scored = {}
    for row in predictions["lines"]:
        if not isinstance(row, dict):
            raise ValueError("Classifier lines must be objects")
        n = row.get("line_no")
        if type(n) is not int or n in scored or n not in expected or row.get("text") != expected[n]:
            raise ValueError("Duplicate, unknown or mismatched classifier source line")
        score = row.get("score")
        if isinstance(score, bool) or not isinstance(score, (float, int)) or not math.isfinite(score) or not 0 <= score <= 1:
            raise ValueError("Classifier score must be finite and between 0 and 1")
        scored[n] = float(score)
    if set(scored) != set(expected):
        raise ValueError("Classifier response does not cover every nonempty source line")
    return scored
