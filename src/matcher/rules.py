"""Deterministic matching: skills (alias table), degree + years, enrollment.

Everything here is code, so the same input always gives the same result and every result
can be explained by pointing at a resume record.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date

# ---------------------------------------------------------------- shared result type


@dataclass
class Result:
    requirement_id: str
    priority: str
    method: str            # alias | rule | llm
    status: str            # supported/partial/insufficient/uncertain  or  met/not_met/unknown
    evidence_ids: list[str] = field(default_factory=list)
    evidence_type: str = "none"   # bullet | listed_only | record | none
    reason: str = ""
    soft: bool = False     # soft skills do not block a recommendation (decided with the team)

    def as_dict(self) -> dict:
        return {"requirement_id": self.requirement_id, "priority": self.priority, "method": self.method,
                "status": self.status, "evidence_ids": self.evidence_ids,
                "evidence_type": self.evidence_type, "reason": self.reason}


# ---------------------------------------------------------------- skills

# Words that mean the job wants more than "has used it" (decision 1A: cap at partial).
PROFICIENCY = re.compile(
    r"\b(expert|expertise|proficien\w*|advanced|strong|deep|extensive|master(y|ed)|fluen\w*|solid|in-depth)\b", re.I)
YEARS_OF = re.compile(r"\b(\d+)\s*\+?\s*(?:years?|yrs?)\b", re.I)

# Aliases too short or too common to search for in free text ("R", "Go", "Excel at ...").
NO_TEXT_SEARCH = {"r", "go", "ml", "dl", "tf", "js", "py", "ray", "lambda", "hive", "requests", "stan",
                  "mice", "excel", "survival", "statistics", "scikit", "torch", "transformers", "mongo"}


def contains(haystack: str, needle: str) -> bool:
    pattern = r"(?<![\w+#])" + re.escape(needle.strip()) + r"(?![\w+#])"
    return re.search(pattern, haystack, re.I) is not None


class SkillIndex:
    """Which canonical skills each resume bullet shows, re-normalized with the CURRENT alias table."""

    def __init__(self, resume: dict, normalizer):
        self.norm = normalizer
        self.names_of = {}          # canonical -> all spellings in the alias table
        for key, canonical in normalizer._lookup.items():
            self.names_of.setdefault(canonical, set()).add(key)
        self.bullet_skills: dict[str, set[str]] = {}
        self.bullet_text: dict[str, str] = {}
        for ev in resume["evidence"]:
            found = {normalizer.canonical(s["raw"]) for s in ev["skills"]}
            self.bullet_skills[ev["id"]] = found
            self.bullet_text[ev["id"]] = ev["source_text"]
        self.listed = {normalizer.canonical(s["raw"]) for s in resume["skills_listed"]}

    def bullets_with(self, canonical: str) -> list[str]:
        """Bullets that name the skill: extracted by the LLM, or written in the text (backup)."""
        spellings = [n for n in self.names_of.get(canonical, {canonical}) if n not in NO_TEXT_SEARCH and len(n) > 2]
        hits = []
        for ev_id, skills in self.bullet_skills.items():
            if canonical in skills or any(contains(self.bullet_text[ev_id], n) for n in spellings):
                hits.append(ev_id)
        return hits


def match_skill(req: dict, idx: SkillIndex, experience_years_for, depth_evidence=None) -> Result:
    """Skill requirement with skills_any_of: any one alternative is enough.

    Depth words ("proficiency", "strong", ...) need more than a mention: a work bullet (job or
    internship) with numbers (scale or result), or 2+ years of full-time work with the skill
    (decision 1B; replaces 1A "always partial"). depth_evidence(bullets) -> (ids, why)."""
    quote = req["source_quote"]
    wants_depth = bool(PROFICIENCY.search(quote))
    years_needed = YEARS_OF.search(quote)
    best: Result | None = None
    rank = {"supported": 3, "partial": 2, "insufficient": 1}

    for skill in req["skills_any_of"]:
        canonical = idx.norm.canonical(skill["raw"])
        bullets = idx.bullets_with(canonical)
        name = skill["raw"]
        if bullets:
            r = Result(req["id"], req["priority"], "alias", "supported", bullets[:3], "bullet",
                       f"{name} is used in {', '.join(bullets[:3])}.")
            if years_needed:
                need = int(years_needed.group(1))
                have = experience_years_for(bullets)
                if have is None or have < need:
                    shown = "unknown" if have is None else f"{have:.1f}"
                    r.status, r.reason = "partial", (f"{name} is used in {', '.join(bullets[:3])}, but the job asks for "
                                                     f"{need}+ years; full-time years with it: {shown}.")
            elif wants_depth:
                word = PROFICIENCY.search(quote).group(0)
                ids, why = depth_evidence(bullets) if depth_evidence else ([], None)
                if ids:
                    r.evidence_ids = ids[:3]
                    r.reason = f"{name} is used in {', '.join(ids[:3])} {why}, which shows the depth the job asks for ('{word}')."
                else:
                    r.status = "partial"
                    r.reason = (f"{name} is used in {', '.join(bullets[:3])}, but the job asks for '{word}' and no work "
                                f"bullet with it shows scale or results, nor 2+ years of full-time use.")
        elif canonical in idx.listed:
            r = Result(req["id"], req["priority"], "alias", "partial", [], "listed_only",
                       f"{name} appears only in the skills section; no bullet shows it being used.")
        else:
            r = Result(req["id"], req["priority"], "alias", "insufficient", [], "none",
                       f"{name} does not appear in the resume.")
        if best is None or rank[r.status] > rank[best.status]:
            best = r
    if len(req["skills_any_of"]) > 1 and best.status != "supported":
        names = " or ".join(s["raw"] for s in req["skills_any_of"])
        best.reason = f"Needs {names}. " + best.reason
    return best


# ---------------------------------------------------------------- dates and years

MONTHS = {m: i for i, m in enumerate(["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"], 1)}
SEASON = {"spring": (1, 5), "summer": (6, 8), "fall": (9, 12), "autumn": (9, 12), "winter": (12, 2)}
PRESENT = {"present", "current", "now", "ongoing"}


def parse_date(text: str | None, as_of: date, end: bool = False):
    """Return (year, month or None) or None. month None = year only. 'Present' -> as_of."""
    if not text:
        return None
    t = text.strip().lower()
    if t in PRESENT:
        return (as_of.year, as_of.month)
    m = re.match(r"([a-z]+)\.?\s+(\d{4})$", t)
    if m:
        word, year = m.group(1)[:3], int(m.group(2))
        if word in MONTHS:
            return (year, MONTHS[word])
        for s, (a, b) in SEASON.items():
            if m.group(1).startswith(s[:3]):
                return (year, b if end else a)
    m = re.match(r"(\d{4})[./-](\d{1,2})$", t) or None
    if m:
        return (int(m.group(1)), int(m.group(2)))
    m = re.match(r"(\d{1,2})/(\d{4})$", t)
    if m:
        return (int(m.group(2)), int(m.group(1)))
    m = re.match(r"(\d{4})$", t)
    if m:
        return (int(m.group(1)), None)
    return None


def duration_years(exp: dict, as_of: date):
    """Stated duration if written, else computed from dates. None if it cannot be computed."""
    if exp.get("stated_duration_years") is not None:
        return float(exp["stated_duration_years"])
    s, e = parse_date(exp.get("start_date"), as_of), parse_date(exp.get("end_date"), as_of, end=True)
    if not s or not e:
        return None
    s_month = s[1] or 1
    e_month = e[1] or 1          # year-only end: count to January (conservative)
    months = (e[0] - s[0]) * 12 + (e_month - s_month) + (1 if e[1] else 0)
    return max(months, 0) / 12


COUNTS = {"full_time", "contract"}                      # decision 2A
NEVER_COUNTS = {"internship", "research", "part_time"}
NON_JOB_TITLE = re.compile(r"\b(intern|internship|assistant|student|fellow|volunteer|TA)\b", re.I)


def classify_experience(exp: dict) -> str:
    """'counts', 'excluded', or 'maybe' (type not written and title looks like a regular job)."""
    if exp.get("employment_type") in COUNTS:
        return "counts"
    if exp.get("employment_type") in NEVER_COUNTS:
        return "excluded"
    if NON_JOB_TITLE.search(exp.get("title") or exp.get("source_text", "")):
        return "excluded"
    return "maybe"


def work_years(resume: dict, as_of: date, only_ids: set[str] | None = None):
    """(confirmed years, possible extra years, ids used, any unknown durations)."""
    confirmed, maybe, used, unknown = 0.0, 0.0, [], False
    for exp in resume["experience"]:
        if only_ids is not None and exp["id"] not in only_ids:
            continue
        kind = classify_experience(exp)
        if kind == "excluded":
            continue
        years = duration_years(exp, as_of)
        if years is None:
            unknown = True
            continue
        used.append(exp["id"])
        if kind == "counts":
            confirmed += years
        else:
            maybe += years
    return confirmed, maybe, used, unknown


# ---------------------------------------------------------------- degree + years (eligibility)

DEGREE_RANK = {"other": 0, "any": 0, "bachelor": 1, "master": 2, "phd": 3}


def education_status(ed: dict, as_of: date) -> str:
    """'completed', 'in_progress', or 'unknown' (year-only end date in the current year)."""
    end = parse_date(ed.get("end_date"), as_of, end=True)
    if end is None:
        return "unknown"
    if (ed.get("end_date") or "").strip().lower() in PRESENT:
        return "in_progress"
    year, month = end
    if month is None:
        return "in_progress" if year > as_of.year else ("completed" if year < as_of.year else "unknown")
    return "in_progress" if (year, month) > (as_of.year, as_of.month) else "completed"


# "3 years of data science experience" / "in Data Analyst roles": which job titles count.
ROLE_HINTS = [
    (r"data scien\w*|quantitative model\w*|machine learning", r"scien|machine learning|\bML\b|quant|statistic|research|model",
     "data science / quantitative"),
    (r"data analyst|business analyst|business intelligence|analytics", r"analyst|analytics|business intelligence|\bBI\b",
     "analyst / BI"),
    (r"data engineer\w*", r"engineer", "data engineering"),
]
DEGREE_NAME = {"bachelor": "bachelor's", "master": "master's", "phd": "PhD", "any": "any", "other": "other"}


def relevant_roles(quote: str):
    """(regex for job titles that count, human label) or (None, '') if the requirement names no kind of role."""
    hits = [(titles, label) for words, titles, label in ROLE_HINTS if re.search(words, quote, re.I)]
    if not hits:
        return None, ""
    return re.compile("|".join(t for t, _ in hits), re.I), " or ".join(lbl for _, lbl in hits) + " "


def match_degree_years(req: dict, resume: dict, as_of: date) -> Result:
    """Eligibility like "MS + 2 years or BS + 3 years". The reason explains the path closest to being met."""
    eds = resume["education"]
    status_of = {e["id"]: education_status(e, as_of) for e in eds}
    done = [DEGREE_RANK.get(e["degree"], 0) for e in eds if status_of[e["id"]] == "completed"]
    maybe_done = [DEGREE_RANK.get(e["degree"], 0) for e in eds if status_of[e["id"]] == "unknown"]
    best_degree, best_possible = max(done, default=0), max(done + maybe_done, default=0)
    confirmed, maybe, used, unknown = work_years(resume, as_of)
    exp_by_id = {e["id"]: e for e in resume["experience"]}
    maybe_ids = [i for i in used if classify_experience(exp_by_id[i]) == "maybe"]
    # Years count in full only if the role is the kind the job names (a Data Engineer's years are
    # not clearly "data science experience"). Other roles can only make the result "unknown".
    roles, kind = relevant_roles(req["source_quote"])
    if roles:
        rel_ids = {e["id"] for e in resume["experience"] if roles.search(e.get("title") or e["source_text"])}
        rel_confirmed = work_years(resume, as_of, only_ids=rel_ids)[0]
        other = [i for i in used if i not in rel_ids and classify_experience(exp_by_id[i]) == "counts"]
    else:
        rel_confirmed, other = confirmed, []

    def title(i):
        return f'{i} "{exp_by_id[i].get("title") or "role"}"'

    found = []          # (status, closeness, sentence); closeness: smaller = closer to being met
    for path in req["qualification_any_of"]:
        need_rank, need_years = DEGREE_RANK[path["degree"]], path["min_years"] or 0
        deg = DEGREE_NAME[path["degree"]]
        need = f"a {deg} degree" + (f" plus {need_years:g} years of full-time {kind}experience (internships do not count)"
                                    if need_years else "")
        if best_possible < need_rank:
            found.append(("not_met", 100 + need_rank, f"Needs {need}; you have no completed {deg} degree."))
        elif best_degree < need_rank:
            ok_years = confirmed + maybe >= need_years or unknown
            found.append(("unknown" if ok_years else "not_met", 50,
                          f"Needs {need}; your {deg} degree ends this year, so it may not be finished yet"
                          + ("." if ok_years else f", and you have {confirmed + maybe:.1f} years of full-time work.")))
        elif rel_confirmed >= need_years:
            found.append(("met", 0, f"Meets: {deg} degree" + (f" and {rel_confirmed:.1f} years of full-time {kind}experience."
                                                               if need_years else ".")))
        elif confirmed + maybe >= need_years or unknown:
            why = []
            if other and confirmed >= need_years:
                why.append(f"you have {confirmed:.1f} full-time years, but {', '.join(title(i) for i in other)} may not "
                           f"count as {kind}experience")
            if maybe_ids:
                why.append(f"{rel_confirmed:.1f} years are confirmed; {', '.join(title(i) for i in maybe_ids)} has no job "
                           f"type stated, and if it was full-time you have {confirmed + maybe:.1f}")
            if unknown:
                why.append("some roles have no dates")
            found.append(("unknown", 10, f"Needs {need}: " + "; ".join(why) + "."))
        else:
            found.append(("not_met", 20 + need_years - (confirmed + maybe),
                          f"Needs {need}; you have {confirmed + maybe:.1f} years of full-time work."))
    order = {"met": 0, "unknown": 1, "not_met": 2}
    status, _, reason = min(found, key=lambda f: (order[f[0]], f[1]))
    ev = ([e["id"] for e in eds] + used) if status != "not_met" else []
    return Result(req["id"], req["priority"], "rule", status, ev, "record" if ev else "none", reason)


# ---------------------------------------------------------------- unresolved eligibility

ENROLLED = re.compile(r"\b(currently pursuing|pursuing an?|currently enrolled|enrolled in|current student|"
                      r"currently a student|rising (junior|senior))\b", re.I)
DEGREE_WORDS = [("phd", r"\b(ph\.?d|doctora)"), ("master", r"\b(master|m\.?s\.?|msc|mba)\b"),
                ("bachelor", r"\b(bachelor|b\.?s\.?|b\.?a\.?|undergrad)")]
# Conditions a resume cannot answer: the user has to confirm them.
UNCHECKABLE = re.compile(r"\b(graduat\w*|located|location|relocat\w*|authoriz\w*|sponsor\w*|citizen\w*|visa|"
                         r"available|availability|university in|related (fields?|majors?)|in (statistics|computer|"
                         r"mathematics|economics))\b", re.I)
# Fields of study a JD may list. If the candidate's field contains one that the JD lists, the
# field condition is met; "or related field" alone cannot be checked by code.
FIELDS = ["statistics", "mathematics", "math", "economics", "computer science", "data science", "applied science",
          "engineering", "physics", "operations research", "information science", "computational"]
FIELD_TERMS = re.compile(r"^(related (fields?|majors?)|in (statistics|computer|mathematics|economics))$")


def field_listed(quote: str, field: str | None) -> bool:
    if not field:
        return False
    q, f = quote.lower(), field.lower()
    return any(w in q and w in f for w in FIELDS)


FRIENDLY = [(r"graduat", "graduation date"), (r"university in", "where your university is"),
            (r"related|^in ", "field of study"), (r"availab", "availability dates"),
            (r"locat|relocat", "location"), (r"authoriz|sponsor|citizen|visa", "work authorization")]


def friendly(extra: list[str]) -> str:
    names = []
    for x in extra:
        name = next((n for pat, n in FRIENDLY if re.search(pat, x)), x)
        if name not in names:
            names.append(name)
    return ", ".join(names)


def match_unresolved_eligibility(req: dict, resume: dict, as_of: date) -> Result:
    quote = req["source_quote"]
    base = dict(requirement_id=req["id"], priority=req["priority"], method="rule")
    extra = sorted({m.group(0).lower() for m in UNCHECKABLE.finditer(quote)})
    if not ENROLLED.search(quote):
        what = friendly(extra) or "this condition"
        return Result(**base, status="unknown", reason=f"A resume cannot show {what}.")

    levels = [lvl for lvl, pat in DEGREE_WORDS if re.search(pat, quote, re.I)]
    current = [(e, education_status(e, as_of)) for e in resume["education"]]
    in_progress = [e for e, st in current if st == "in_progress"]
    unclear = [e for e, st in current if st == "unknown"]
    if levels:
        in_progress_ok = [e for e in in_progress if e["degree"] in levels]
        unclear_ok = [e for e in unclear if e["degree"] in levels]
    else:
        in_progress_ok, unclear_ok = in_progress, unclear
    need = " or ".join(DEGREE_NAME[x] for x in levels) if levels else "degree"

    if in_progress_ok:
        ids = [e["id"] for e in in_progress_ok]
        if any(field_listed(quote, e.get("field")) for e in in_progress_ok):
            extra = [x for x in extra if not FIELD_TERMS.match(x)]      # field condition is met
        if extra:
            return Result(**base, status="unknown", evidence_ids=ids, evidence_type="record",
                          reason=f"You are enrolled ({', '.join(ids)}); a resume cannot show the other conditions: {friendly(extra)}.")
        return Result(**base, status="met", evidence_ids=ids, evidence_type="record",
                      reason=f"You are enrolled ({', '.join(ids)}).")
    if unclear_ok:
        ids = [e["id"] for e in unclear_ok]
        return Result(**base, status="unknown", evidence_ids=ids, evidence_type="record",
                      reason=f"Your degree {', '.join(ids)} ends this year, so you may no longer be enrolled when the job starts.")
    if in_progress:
        e = in_progress[0]
        return Result(**base, status="not_met",
                      reason=f"Requires a current {need} program; you are enrolled in a {DEGREE_NAME[e['degree']]} program.")
    return Result(**base, status="not_met",
                  reason=f"Requires a current {need} program; your degrees are finished (as of {as_of.isoformat()}).")
