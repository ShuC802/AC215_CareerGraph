"""Infer entry-level recommendation metadata from grounded parser records.

Works on both parser outputs: ``JDRequirements.requirements`` (MS2 / union parser;
kind "qualification", priority eligibility/required/preferred, status
resolved/unresolved) and ``ClassifiedJD.candidate_requirements`` (three arrays).

Rule (MS4): title keywords (intern / new grad / campus) decide first. Otherwise any
non-preferred requirement whose minimum professional experience is above two years
excludes the job. Preferred experience never excludes.

* required and unspecified priorities both count: the parser marks "unspecified"
  whenever a line and its heading do not say required/preferred, which covers many
  real minimums ("5+ years of experience" under a plain "Qualifications" heading).
* A year value counts only when the quote states it as a minimum. "Up to / less
  than N years" is a maximum and never excludes.
* OR alternatives take the lowest path; separate requirements are AND (the highest).
* needs_review rows still provide exclusion evidence, because grounding already
  verified that the number is in the quote; they only block the positive
  ``new_grad`` label.
"""
from __future__ import annotations

import math
import re

from . import parse_contract  # noqa: F401 - puts src/jd-parser on sys.path
from .contract import careergraph_level
from qualification_terms import minimum_years  # noqa: E402

LEVEL_VERSION = "required-experience-level-v2"
_YEAR_KINDS = {"experience", "education", "qualification"}
MAX_ENTRY_YEARS = 2
# No entry-relevant experience minimum is this large; a bigger number is company
# history ("for more than 90 years") misread as a requirement.
MAX_PLAUSIBLE_YEARS = 20


def requirement_years(row) -> float | None:
    """Minimum years a single requirement asks for, or None when it states none."""
    quote = row.source_quote
    textual = minimum_years(quote)
    paths = row.qualification_any_of or []
    structured = []
    if any(p.min_years is not None for p in paths):
        # An OR path without years allows zero years.
        structured = [p.min_years if p.min_years is not None else 0.0 for p in paths]
        # Drop values the quote only states as a maximum ("up to 3 years").
        structured = [v for v in structured if math.isfinite(v) and v >= 0 and (v == 0 or v in textual)]
    if not structured and not re.search(r"\bexperience\b", quote, re.I):
        # Text-only evidence must say "experience": "within 2 years of graduation",
        # "a 3 year program" and "for more than 90 years" are not experience minimums.
        return None
    if not structured and not textual:
        return None
    if structured:
        return min(structured)  # OR paths: the easiest path decides
    if re.search(r"\bor\b", quote, re.I):
        return None  # unstructured alternatives ("3 years or equivalent training"): see infer_level
    return max(textual)  # "2+ years overall, at least 1 year in X": all must hold


def _unstructured_alternative(row) -> bool:
    return (not any(p.min_years is not None for p in row.qualification_any_of or [])
            and bool(minimum_years(row.source_quote)) and bool(re.search(r"\bor\b", row.source_quote, re.I)))


def infer_level(title: str, parsed) -> dict:
    title_level = careergraph_level(title)
    if title_level:
        return {"version": LEVEL_VERSION, "level": title_level, "recommendation_eligible": True,
                "reason": "title", "required_min_years": None, "evidence_ids": [], "unresolved_ids": []}
    years, evidence, uncertain = [], [], []
    rows = parsed.requirements if hasattr(parsed, "requirements") else parsed.candidate_requirements
    for row in rows:
        if row.priority == "preferred":
            continue
        value = requirement_years(row)
        if value is not None and value > MAX_PLAUSIBLE_YEARS:
            uncertain.append(row.id)
            continue
        if (_unstructured_alternative(row)
                or row.status != "resolved" and (value is not None or row.kind in _YEAR_KINDS)):
            uncertain.append(row.id)
        if value is None:
            continue
        years.append(value)
        evidence.append(row.id)
    minimum = max(years) if years else None  # separate requirements are AND
    excluded = minimum is not None and minimum > MAX_ENTRY_YEARS
    return {"version": LEVEL_VERSION,
            "level": "new_grad" if minimum is not None and not excluded and not uncertain else None,
            "recommendation_eligible": not excluded,
            "reason": ("required_experience_over_2" if excluded else "experience_uncertain" if uncertain
                       else "required_experience" if minimum is not None else "experience_unspecified"),
            "required_min_years": minimum, "evidence_ids": evidence, "unresolved_ids": uncertain}
