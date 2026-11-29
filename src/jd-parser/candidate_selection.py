"""Source-preserving classifier selection with additive, narrow Python rescue."""
from __future__ import annotations

import hashlib
import json
import math
import re
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from clause_router import _BULLET, _heading

SELECTION_VERSION = "classifier-selection-v1"
DEFAULT_THRESHOLD = 0.01
ALIASES = Path(__file__).resolve().parents[2] / "data" / "aliases.json"


class SkillVocabulary:
    def __init__(self, path: Path = ALIASES):
        raw = Path(path).read_bytes()
        data = json.loads(raw)
        self.sha256 = hashlib.sha256(raw).hexdigest()
        self.patterns = [
            (canonical, re.compile(r"(?<!\w)(?:" + "|".join(
                re.escape(name) for name in [canonical, *names]) + r")(?!\w)", re.I))
            for canonical, names in data["skills"].items()
        ]

    def mentions(self, text: str) -> list[str]:
        hits = sorted((m.start(), m.end(), m.group()) for _, p in self.patterns for m in p.finditer(text))
        # Preserve source spelling and remove overlapping aliases (e.g. Spark / Apache Spark).
        out, end = [], -1
        for start, stop, raw in sorted(hits, key=lambda x: (x[0], -x[1])):
            if start >= end:
                out.append(raw)
                end = stop
        return out

    def knows(self, text: str) -> bool:
        return any(pattern.fullmatch(text) for _, pattern in self.patterns)


_TECH_CATEGORY = re.compile(
    r"\b(?:systems?|tools?|technologies|languages?|frameworks?|libraries|stack|platforms?|"
    r"storage|visualization|mlops|development|observability)\b|ML/AI", re.I)
_ACTION = re.compile(r"\s*(?:build|master|use|leverage|formulate|develop|design|implement|support|deliver)\b", re.I)
_BENEFIT = re.compile(r"\b(?:leave|insurance|bonus|salary|benefits?|compensation)\b", re.I)
_DEGREE = re.compile(r"\b(?:bachelor|master|ph\.?d|b\.?s\.?|m\.?s\.?)\b", re.I)
_YEARS = re.compile(r"\b\d+(?:\.\d+)?\+?\s*(?:years?|yrs?)\b", re.I)
_DURATION = re.compile(r"\b\d+\s*[- ]\s*(?:months?|weeks?|years?)\b", re.I)
_EMPLOYMENT = re.compile(r"\b(?:temporary employment|employment engagement|internship|contract (?:role|position|duration))\b", re.I)
_EXPLICIT = re.compile(r"\b(?:must|mandatory|required|requires?|need to|at least)\b", re.I)
_PERSON = re.compile(r"\b(?:you|applicants?|candidates?|students?)\b", re.I)
_AUTH = re.compile(r"\b(?:work authorization|authorized to work|citizenship|security clearance)\b", re.I)
_SPONSORSHIP = re.compile(r"\b(?:visa sponsorship (?:is|will be) not (?:offered|provided|available)|"
    r"(?:we|the company) (?:do not|cannot|will not) (?:offer|provide) (?:visa )?sponsorship)\b", re.I)
_OFFICE = re.compile(r"\b(?:in[- ]office|on[- ]site|in the .{0,35}office)\b", re.I)
_DAYS = re.compile(r"\b\d+\s+days?\s+(?:per|a|each)\s+week\b", re.I)
_ENROLLMENT = re.compile(r"\b(?:currently enrolled|currently pursuing|enrolled in)\b", re.I)
_MONTH = r"(?:January|February|March|April|May|June|July|August|September|October|November|December)"
_DATE = re.compile(rf"\b(?:{_MONTH}(?:\s+\d{{1,2}},?)?\s+20\d{{2}}|20\d{{2}}-\d{{2}}-\d{{2}})\b", re.I)


def technical_list(text: str, vocabulary: SkillVocabulary) -> bool:
    if ":" not in text:
        return False
    prefix, body = text.split(":", 1)
    entries = [v.strip() for v in re.split(r"[,;]", body) if v.strip()]
    return bool(len(prefix.split()) <= 8 and _TECH_CATEGORY.search(prefix)
        and not _ACTION.match(prefix) and not re.search(r"\b(?:benefits?|compensation|salary|about|responsibilit\w*|duties)\b", prefix, re.I)
        and len(entries) >= 3 and all(len(v.split()) <= 18 for v in entries)
        and vocabulary.mentions(body))


def eligibility_signal(text: str) -> str | None:
    """Require concrete applicant language; generic benefits/policies do not qualify."""
    if _BENEFIT.search(text):
        return None
    if _DURATION.search(text) and _EMPLOYMENT.search(text):
        return "employment_duration"
    if _DEGREE.search(text) and _YEARS.search(text) and re.search(r"\bexperience\b", text, re.I):
        return "degree_and_years"
    if _SPONSORSHIP.search(text):
        return "work_authorization"
    if _AUTH.search(text) and _EXPLICIT.search(text):
        return "work_authorization"
    if re.search(r"\bG\.?P\.?A\.?\b", text, re.I) and re.search(r"\d(?:\.\d+)?", text) and _EXPLICIT.search(text):
        return "gpa"
    if _ENROLLMENT.search(text) and _PERSON.search(text) and _EXPLICIT.search(text):
        return "enrollment"
    if re.search(r"\bgraduat\w*\b", text, re.I) and _DATE.search(text) and _EXPLICIT.search(text):
        return "graduation_window"
    if _OFFICE.search(text) and _DAYS.search(text) and re.search(r"\b(?:must|required|expected to)\b", text, re.I):
        return "workplace"
    if re.match(r"\s*Location\s*:\s*\S", text, re.I):
        return "location"
    if re.match(r"\s*(?:the\s+)?start(?:ing)? date\s*(?::|is\b)", text, re.I) and _DATE.search(text):
        return "start_date"
    return None


def rescue_reason(text: str, vocabulary: SkillVocabulary) -> str | None:
    if technical_list(text, vocabulary):
        return "technical_list"
    signal = eligibility_signal(text)
    return "explicit_" + signal if signal else None


@dataclass(frozen=True)
class SourceLine:
    line_no: int
    text: str
    raw: str
    section_heading: str
    section_kind: str
    is_heading: bool
    score: float
    selected: bool
    reason: str


@dataclass(frozen=True)
class Selection:
    source_sha256: str
    classifier_model: str
    threshold: float
    aliases_sha256: str
    lines: list[SourceLine]
    version: str = SELECTION_VERSION

    def to_dict(self) -> dict:
        return asdict(self)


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


def select_lines(description: str, predictions: dict, *, threshold: float = DEFAULT_THRESHOLD,
                 vocabulary: SkillVocabulary | None = None) -> Selection:
    if isinstance(threshold, bool) or not math.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("threshold must be finite and between 0 and 1")
    vocabulary = vocabulary or SkillVocabulary()
    scored = validate_predictions(description, predictions)
    expected = {i: _BULLET.sub("", raw.strip()).strip()
                for i, raw in enumerate(description.splitlines(), 1) if i in scored}
    heading = kind = ""
    lines = []
    for n, raw in enumerate(description.splitlines(), 1):
        if n not in expected:
            continue
        text = expected[n]
        next_kind = _heading(text)
        is_heading = next_kind is not None
        reason = "heading_context" if is_heading else "classifier_threshold" if scored[n] >= threshold else rescue_reason(text, vocabulary)
        selected = not is_heading and bool(reason)
        # OR is structure, never a standalone requirement, even if a model scores it highly.
        if text.casefold() == "or" and not is_heading:
            selected, reason = False, "discarded"
        lines.append(SourceLine(n, text, raw, heading, kind, is_heading, scored[n], selected, reason or "discarded"))
        if is_heading:
            heading, kind = text, next_kind
    # An accepted degree alternative must not lose its neighboring OR path.
    # Extend the whole chain before restoring connectors, rather than converting OR to a requirement.
    changed = True
    def degree_path(value):
        return bool(_DEGREE.search(value) or re.search(r"\bequivalent\b.*\bexperience\b", value, re.I))

    while changed:
        changed = False
        for i in range(1, len(lines) - 1):
            row, before, after = lines[i], lines[i - 1], lines[i + 1]
            if (row.text.casefold() == "or" and not before.is_heading and not after.is_heading
                    and degree_path(before.text) and degree_path(after.text) and (before.selected or after.selected)):
                for index in (i - 1, i + 1):
                    if not lines[index].selected:
                        lines[index] = replace(lines[index], selected=True, reason="qualification_path_context")
                        changed = True
    # Restore only connectors whose immediate content neighbors are both retained.
    for i in range(1, len(lines) - 1):
        row, before, after = lines[i], lines[i - 1], lines[i + 1]
        if row.text.casefold() == "or" and before.selected and after.selected and not before.is_heading and not after.is_heading:
            lines[i] = replace(row, selected=True, reason="qualification_connector")
    return Selection(hashlib.sha256(description.encode()).hexdigest(), str(predictions.get("model", "unspecified")),
                     threshold, vocabulary.sha256, lines)
