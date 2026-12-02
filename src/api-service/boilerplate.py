"""Drop employer boilerplate that the JD parser kept as a requirement.

Temporary safety net (MS4). The union parser keeps every line the MS2 rules keep, and
those rules sometimes keep equal-opportunity statements, accommodation notices, pay
ranges and benefits text that sit under a requirements-like heading. Matching them
against a resume produces "Missing: Expected annual base salary range". The real fix
belongs in the parsing pipeline (let the line classifier veto such lines); until then
the API removes them before matching.

Patterns are whole phrases, never single words: "3+ years ... inclusive of an MS" is a
real requirement, "an inclusive and accessible recruiting experience" is not.
"""

from __future__ import annotations

import re

VERSION = "boilerplate-filter-v1"

_PHRASES = [
    # equal opportunity and non-discrimination
    r"\bequal (?:employment )?opportunit", r"\bEEO\b", r"\bdo(?:es)? not discriminate\b",
    r"\bwithout regard to (?:race|color|religion|sex|gender|age|national origin)",
    r"\bcommitted to (?:building |creating |fostering |providing )?(?:a |an )?(?:diverse|inclusive)",
    r"\bdiverse (?:and|&) inclusive\b", r"\binclusive and accessible\b", r"\bvaried backgrounds\b",
    # accommodation and accessibility notices
    r"\breasonable accommodation", r"\baccessibility accommodation", r"\bneed an accommodation\b",
    r"\bperson with a disability\b",
    # pay and benefits
    r"\b(?:salary|pay|compensation|wage) (?:range|transparency)\b", r"\bbase (?:salary|pay)\b",
    r"\bannual salary\b", r"\bhourly (?:rate|pay|wage)\b", r"\bexpected (?:annual|hourly|base)\b",
    r"\banticipated weekly hours\b", r"\bpackage of benefits\b",
    r"\bbenefits? (?:include|package|available|offered|program)", r"\bpaid time off\b", r"\b401\s?\(?k\)?",
    r"\b(?:medical|dental|vision) (?:insurance|coverage|benefits)\b", r"\bequity (?:grant|package)s?\b",
    r"\boffers? (?:competitive|comprehensive) (?:compensation|benefits|pay|salary)",
    r"\bpublic benefit corporation\b", r"\$\s?\d[\d,.]*\s?(?:k\b|-|–|to\b|per\b|/)",
    r"\baccommodations?\b", r"\breasonable adjustments\b", r"\bdisabilit(?:y|ies)\b",
    r"\baccessibility statement\b", r"\baccessible (?:hiring|interview|recruiting|application)",
    r"\binclusive (?:team|culture|community|environment|workplace|parental leave)\b",
    r"\binclusion statement\b",
    r"\b(?:our|global|mental health|health|commuter|parking|flexible|epic|top-tier|intern) benefits\b",
    r"\bbenefits (?:&|and) perks\b", r"\bperks\b", r"\blife insurance\b",
    r"\b(?:comprehensive|private) (?:medical|health) insurance\b", r"\bhealth insurance:",
    r"\b(?:expected|starting|competitive|total|equity) compensation\b",
    r"\bcompensation (?:information|is based|may vary)\b", r"\bcompetitive salary\b",
    r"\b(?:gross )?salary for this position\b", r"\bgross salary\b", r"\bstock options\b",
    r"\bequity (?:program|compensation)\b", r"\bconsidered to be wages\b",
    # disclaimers and legal notices
    r"\bjob description is intended\b", r"\bnot (?:intended to be )?(?:an )?(?:exhaustive|all-inclusive) list\b",
    r"\bE-Verify\b", r"\bprivacy (?:notice|policy)\b", r"\bculture at \w+ and benefits\b",
]
_PATTERN = re.compile("|".join(_PHRASES), re.I)
# A quote that is only a heading, such as "Benefits:" or "Accessibility".
_HEADING_ONLY = re.compile(r"^\s*(?:accessibility|benefits|perks|compensation|salary|pay transparency|"
                           r"equal opportunity employer|eeo statement)\s*:?\s*$", re.I)


def is_boilerplate(quote: str) -> bool:
    return bool(_HEADING_ONLY.match(quote) or _PATTERN.search(quote))


def strip_boilerplate(jd: dict) -> tuple[dict, list[dict]]:
    """(the JD without boilerplate requirements, the removed requirements)."""
    kept, removed = [], []
    for requirement in jd.get("requirements", []):
        (removed if is_boilerplate(requirement.get("source_quote", "")) else kept).append(requirement)
    return {**jd, "requirements": kept}, removed
