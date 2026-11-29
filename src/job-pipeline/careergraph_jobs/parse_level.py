"""Infer entry-level recommendation metadata from grounded parser records."""
from __future__ import annotations

import math
import re

from .contract import careergraph_level

LEVEL_VERSION = "required-experience-level-v1"
YEARS = re.compile(r"\b(\d+(?:\.\d+)?)\s*(?:[-–—]\s*\d+(?:\.\d+)?)?\+?\s*(?:years?|yrs?)\b", re.I)


def infer_level(title: str, parsed) -> dict:
    title_level = careergraph_level(title)
    if title_level:
        return {"version": LEVEL_VERSION, "level": title_level, "recommendation_eligible": True,
                "reason": "title", "required_min_years": None, "evidence_ids": []}
    years, evidence, uncertain = [], [], []
    for row in parsed.candidate_requirements:
        if row.priority != "required":
            continue
        paths = row.qualification_any_of
        if row.status != "resolved":
            uncertain.append(row.id)
            continue
        if paths:
            if all(p.min_years is None for p in paths):
                continue
            # An OR path with no year requirement allows zero years.
            values = [p.min_years if p.min_years is not None else 0 for p in paths]
            if any(not math.isfinite(v) or v < 0 for v in values):
                uncertain.append(row.id)
                continue
            years.append(min(values))
        elif re.search(r"\bor\b", row.source_quote, re.I):
            uncertain.append(row.id)  # No safe structured OR paths.
            continue
        else:
            values = [float(m.group(1)) for m in YEARS.finditer(row.source_quote)]
            if not values:
                continue
            years.append(max(values))
        evidence.append(row.id)
    minimum = max(years) if years else None  # Separate required conditions are AND.
    excluded = minimum is not None and minimum > 2
    return {"version": LEVEL_VERSION,
            "level": "new_grad" if minimum is not None and not excluded and not uncertain else None,
            "recommendation_eligible": not excluded,
            "reason": "required_experience_over_2" if excluded else "experience_uncertain" if uncertain
                      else "required_experience" if minimum is not None else "experience_unspecified",
            "required_min_years": minimum, "evidence_ids": evidence, "unresolved_ids": uncertain}
