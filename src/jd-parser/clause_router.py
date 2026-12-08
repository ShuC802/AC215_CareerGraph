"""Route JD lines before extraction. Keep exact source text throughout.

The rules classify only explicit headings and wording. An unfamiliar candidate
goes to the LLM; a clear but structurally complex requirement stays unresolved
with its full quote so neither the parser nor matcher invents an AND/OR rule.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field

from models import Requirement


@dataclass(frozen=True)
class Clause:
    id: str
    quote: str
    section: str | None
    purpose: str = "classification"
    priority: str | None = None


@dataclass
class Route:
    requirements: list[Requirement]
    pending: list[Clause]
    ignored: list[tuple[str, str]]
    # line number -> (decision, reason); decision is "kept", "ignored" or "rescued".
    decisions: dict[int, tuple[str, str]] = field(default_factory=dict)
    rescued: list[Clause] = field(default_factory=list)


_BULLET = re.compile(r"^\s*(?:[-*•▪●◦·]|\d+[.)])\s+")
_OPTIONAL = re.compile(r"\b(?:is|are|will be|would be)\s+a\s+plus\b|\b(?:nice to have|bonus points?|not required)\b|^bonus\s*:|^preferred\b|\bpreferred\.?$", re.I)
_GATE = re.compile(
    r"\b(?:bachelor|master|phd|degree|currently pursuing|enrolled|internship agreement|"
    r"work authorization|visa|citizenship|clearance|years? of experience|"
    r"full[- ]time|part[- ]time|hours?\s*/\s*week|start(?:ing)? date|duration|location|"
    r"available during|in[- ]office|expected to work in the office)\b"
    r"|\b(?:g\.?p\.?a\.?|grade point average|available for a period of|\d+\s*[-–]\s*\d+\s*weeks?)\b"
    r"|\b\d+(?:\s*[-–]\s*\d+)?\+?\s*(?:years?|yrs?)\b",
    re.I,
)
_EXPLICIT = re.compile(
    r"\b(?:must|require[ds]?|need(?:s|ed)?|should have|experience with|"
    r"familiarity with|proficien(?:t|cy) in|knowledge of|fluen(?:t|cy) in|"
    r"comfortable with|ability to|strong foundation in|ideal candidate|"
    r"you (?:have|bring))\b",
    re.I,
)
_LOGISTICS = re.compile(r"^(?:(?:starting? date|duration|location|work(?:ing)? hours|work schedule|internship program)\s*:|this (?:role|internship) will be (?:based|in[- ]office))", re.I)
_NO_EXPERIENCE = re.compile(r"\bno professional work experience required\b", re.I)
_NO_FIXED_CREDENTIAL = re.compile(r"\bdo not require any particular credential or experience\b", re.I)
_REQUIRED_SUFFIX = re.compile(r"(?:—|–|-)\s*required\s*$", re.I)
_BOILERPLATE = re.compile(
    r"\b(?:equal opportunity employer|reasonable accommodations? .*interview|"
    r"expected base (?:pay|salary) range|salary ranges? are|selected incumbent will be placed|"
    r"all qualified applicants will receive consideration|"
    r"flexible work models where possible|corporate security responsibility|"
    r"all activities involving access to .*assets, information, and networks|"
    r"periodic mandatory security trainings|pre-employment checks|"
    r"recruiting team prepare for candidate interviews)\b",
    re.I,
)
_MIXED_PRIORITY = re.compile(r"[;,]\s*(?:bonus points?|preferred|nice to have)\b", re.I)
_APPLICANT_GATE = re.compile(r"\b(?:you must|candidate must|applicants? must|must have|requires?\s+(?:a|an|at least)|currently pursuing|work authorization)\b", re.I)
_SIMPLE_SKILL = re.compile(
    r"^(?:experience|familiarity|proficiency|knowledge)\s+(?:with|in|of)\s+(?P<names>.+)$",
    re.I,
)
_DEGREE_WORD = re.compile(r"\b(?:bachelor|master|doctorate|ph\.?d\.?|pharmd|m\.?d\.?)\b", re.I)
_YEAR_WORD = re.compile(r"\b\d+(?:\.\d+)?(?:\s*[-–]\s*\d+(?:\.\d+)?)?\+?\s*(?:years?|yrs?)\b", re.I)


def _compound_qualification(line: str) -> bool:
    """Route degree/year alternatives to the model; simple gates stay local."""
    return bool(_DEGREE_WORD.search(line) and _YEAR_WORD.search(line)
                and re.search(r"\bor\b", line, re.I))


def _heading(line: str) -> str | None:
    """Recognize a heading, not an ordinary sentence containing the same word."""
    clean = "".join(ch for ch in line.strip().lower()
                    if not unicodedata.category(ch).startswith(("S", "M")))
    s = re.sub(r"[^\w\s-]+$", "", clean).strip().rstrip(":：. ").strip()
    if ":" in s:
        prefix, suffix = s.split(":", 1)
        if prefix.strip() in {"about the internship", "recruitment process", "your mission (if you accept it)"} and not re.search(r"[a-z0-9]", suffix):
            s = prefix.strip()
    if len(s.split()) > 16:
        return None
    # A colon followed by content makes this a clause, not an empty heading.
    # For example "Bonus: prior experience ..." is a preferred condition.
    if ":" in s and s.split(":", 1)[1].strip():
        return None
    if s == "internship experience and compensation":
        return "discard"
    if re.search(r"^(?:minimum|basic|required|essential|must[- ]have)\b.*(?:qualification|requirement|skill|experience)|^education and experience required$|^(?:requirements?|qualifications?|experiences?|key qualifications|job qualifications|skills & experience|ideal candidate)$|^you are in the right place if$|^what you (?:bring|need)$|^what you.ll need$|^what do you bring to the table$|^what we(?:(?:.re)|(?: are))? looking for$|^who we(?:.re)? looking for$|^who are we looking for$|^what are we looking for$|^we.d love to hear from you if you have$|^we.re excited about you because you have$|^you should have$|^you may be a fit if you have$|^the ideal candidate will have the following skills and experience$|^what you should show up ready to teach anyone on your first day$|^what we (?:require|value)$|^in addition you have$|^who you are$|^about you$|^all about you$|^you have$", s):
        return "required"
    if re.search(r"^(?:preferred|desired|bonus|nice[- ]to[- ]haves?|good to have|would be a plus|highly desired skills|you could be an especially great fit|you might thrive in this role if)\b|^bonus point$|^we prefer$|^qualifications/nice to have$", s):
        return "preferred"
    if re.search(r"^(?:responsibilities|key responsibilities|core responsibilities|your mission|the role|about the (?:role|team/role)|what you.ll do|what you will do|what will your day look like|some projects you could work on|what to expect from the role|in this role,? you will|key responsibilities of the role include|duties|key actions?)\b|^you will$", s):
        return "responsibility"
    if re.search(r"^(?:about (?:us|the company|back market)|who we are|why (?:join|should you join|work at)|what we (?:can )?offer|what you can expect of us|benefits|employee benefits|perks|pay transparency|compensation|salary|pay ranges?|salary ranges?|base salary pay range|application deadline|sponsorship|recruitment process|hiring process|interview process|equal opportunity|corporate security responsibility|a leader in personalized|a global network|backgrounds that often do well|what this role is not|technologies & tools we use|tools we use)\b", s):
        return "discard"
    if re.fullmatch(r"(?:about the internship|internship details|job details|employment details|job location|job schedule|logistics|location and workplace|location)", s):
        return "logistics"
    return None


def _simple_skills(quote: str) -> list[list[str]] | None:
    clean = re.sub(r"\s+(?:is|will be|would be)\s+a\s+plus\.?$", "", quote.strip(), flags=re.I).rstrip(".")
    match = _SIMPLE_SKILL.fullmatch(clean)
    if not match:
        return None
    names = match.group("names").strip()
    # Short, literal tool names only; descriptions and examples stay as raw clauses.
    if len(names.split()) > 5 or "," in names or "(" in names:
        return None
    parts = re.split(r"\s+(?:or|and)\s+", names, flags=re.I)
    if any(len(part.split()) > 2 or re.search(r"\b(?:common|basic|similar|such|tools|frameworks|experience)\b", part, re.I) for part in parts):
        return None
    if re.search(r"\s+or\s+", names, re.I):
        return [[part.strip() for part in re.split(r"\s+or\s+", names, flags=re.I)]]
    if re.search(r"\s+and\s+", names, re.I):
        return [[part.strip()] for part in re.split(r"\s+and\s+", names, flags=re.I)]
    return [[names]]


def _rule_requirements(quote: str, section: str | None, priority: str) -> list[Requirement]:
    gate = priority == "eligibility"
    qualification = bool(_GATE.search(quote) or _NO_EXPERIENCE.search(quote))
    groups = None if gate else _simple_skills(quote)
    if groups:
        return [Requirement(
            id="R1", priority=priority, kind="skill", section=section,
            source_quote=quote, skills_any_of=[{"raw": name} for name in group],
            qualification_any_of=None, parsed_by="rule", status="resolved",
        ) for group in groups]
    return [Requirement(
        id="R1", priority=priority,
        kind="qualification" if qualification else "capability",
        section=section, source_quote=quote, skills_any_of=None,
        qualification_any_of=None, parsed_by="rule",
        # Only a simple capability is fully structured. Qualification and
        # mixed tool/learning clauses must keep the complete source wording.
        status="unresolved" if qualification or gate else "resolved",
    )]


def route(description: str, rescue=None) -> Route:
    """Route each source line once: rule extraction, model review, or ignore.

    ``rescue(line_no, reason) -> bool`` may overturn an ignore decision; the line
    then goes to model review (which may still return no parts) with its section
    as context. Headings are structure and are never rescued.
    """
    requirements: list[Requirement] = []
    pending: list[Clause] = []
    ignored: list[tuple[str, str]] = []
    decisions: dict[int, tuple[str, str]] = {}
    rescued: list[Clause] = []

    def ignore(number: int, line: str, reason: str) -> None:
        if reason != "heading" and rescue is not None and rescue(number, reason):
            clause = Clause(f"C{number}", line, section_name)
            pending.append(clause)
            rescued.append(clause)
            decisions[number] = ("rescued", reason)
            return
        ignored.append((line, reason))
        decisions[number] = ("ignored", reason)
    section: str | None = None
    section_name: str | None = None
    lines = description.splitlines()
    skip: set[int] = set()
    for number, raw in enumerate(lines, 1):
        if number in skip:
            continue
        if not raw.strip():
            continue
        line = _BULLET.sub("", raw.strip()).strip()
        heading = _heading(line)
        if heading is not None:
            section, section_name = heading, line
            ignore(number, line, "heading")
            continue
        if not line:
            continue
        if _BOILERPLATE.search(line):
            ignore(number, line, "boilerplate")
            continue
        if _NO_EXPERIENCE.search(line) or _NO_FIXED_CREDENTIAL.search(line):
            # This removes a minimum; it is not a condition the applicant must
            # prove, so it must not create an unknown eligibility gate.
            if _NO_FIXED_CREDENTIAL.search(line) and section == "required":
                section = "preferred"
            ignore(number, line, "no fixed credential or experience minimum")
            continue
        if section == "discard" and not (_LOGISTICS.match(line) or (_GATE.search(line) and _APPLICANT_GATE.search(line))):
            ignore(number, line, "discard section")
            continue
        if section == "responsibility" and not (_APPLICANT_GATE.search(line) and _GATE.search(line)):
            ignore(number, line, "responsibility section")
            continue
        # Some JDs place each OR path on its own line. Preserve the original
        # multi-line span, including the OR separators, as one evidence quote.
        if section in {"required", "preferred"} and _DEGREE_WORD.search(line):
            end = number - 1
            while end + 2 < len(lines) and lines[end + 1].strip().lower() == "or" \
                    and _DEGREE_WORD.search(lines[end + 2]):
                end += 2
            if end > number - 1 and _YEAR_WORD.search("\n".join(lines[number - 1:end + 1])):
                quote = "\n".join(lines[number - 1:end + 1])
                pending.append(Clause(f"C{number}", quote, section_name, "qualification", section))
                skip.update(range(number + 1, end + 2))
                continue
        if _compound_qualification(line) and section in {"required", "preferred"}:
            pending.append(Clause(f"C{number}", line, section_name, "qualification", section))
            continue
        if _MIXED_PRIORITY.search(line):
            pending.append(Clause(f"C{number}", line, section_name))
            continue
        if _REQUIRED_SUFFIX.search(line):
            priority = "required"
        elif _LOGISTICS.match(line):
            priority = "eligibility"
        elif _OPTIONAL.search(line):
            priority = "preferred"
        elif section in {"required", "preferred", "logistics"}:
            priority = "preferred" if section == "preferred" else (
                "eligibility" if section == "logistics" or _GATE.search(line) else section)
        elif _GATE.search(line) and (_EXPLICIT.search(line) or section == "logistics"):
            priority = "eligibility"
        elif _EXPLICIT.search(line):
            # Outside a qualifications section, the same wording may describe
            # the job rather than an applicant condition. Ask the model.
            pending.append(Clause(f"C{number}", line, section_name))
            continue
        elif section in {"responsibility", "discard"}:
            ignore(number, line, section)
            continue
        else:
            ignore(number, line, "no requirement signal")
            continue

        # A narrative paragraph can contain several conditions. Have the LLM
        # split it; a short list item remains an exact, auditable source quote.
        if len(line) > 450 and len(re.findall(r"[.!?]\s+", line)) > 1:
            pending.append(Clause(f"C{number}", line, section_name))
            continue
        requirements.extend(_rule_requirements(line, section_name, priority))
    for number, raw in enumerate(lines, 1):
        if raw.strip() and _BULLET.sub("", raw.strip()).strip() and number not in decisions:
            decisions[number] = ("kept", "rule_or_review")
    for index, req in enumerate(requirements, 1):
        req.id = f"R{index}"
    if not requirements and not pending:
        # Unknown language, flattened one-line export, or an unseen heading.
        # Never silently accept an empty parse for a non-empty job description.
        pending.append(Clause("C0", description, None))
    return Route(requirements, pending, ignored, decisions, rescued)
