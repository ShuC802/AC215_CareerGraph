"""Recommender: match results for one resume -> one recommendation report (all code, no LLM).

Per job: the matcher's action (apply / reframe / build / needs_review) plus short, prioritized notes
that quote the resume bullet they are about. Across jobs: a ranking, the skills to show on the
resume (listed but never used in a bullet), and what to build (missing skills and capabilities). Every note cites requirement ids and resume ids, and code checks them.

Note types (team decision):
    reframe - the resume shows it, but only partly (skills list only, no depth shown, part of the requirement)
    build   - no evidence at all (insufficient)
    review  - the user must decide or confirm (eligibility unknown / not met, uncertain, soft skills)
"""

from __future__ import annotations

import re
import sys
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parents[1]
sys.path[:0] = [str(REPO / "schemas"), str(REPO / "shared"), str(REPO / "src" / "matcher")]

from judge import NO_JUDGMENT, is_soft  # noqa: E402  (same soft-skill rule as the matcher)
from models import JDRequirements, MatchResult, RecommendationReport, ResumeProfile  # noqa: E402
from normalize import Normalizer  # noqa: E402
from recommend import ACTION_ORDER  # noqa: E402  (same action order as the matcher)
from rules import NO_TEXT_SEARCH, SkillIndex  # noqa: E402  (same skill names as the matcher's text search)

RECOMMENDER_VERSION = "recommender-v0.8"
MAX_NOTES = 6

# Lower number = shown first.
PRIORITY = {
    "eligibility_not_met": 0, "eligibility_unknown": 1,
    "required_build": 2, "required_reframe": 3, "required_review": 4,
    "preferred_build": 5, "preferred_reframe": 6, "preferred_review": 7,
    "soft_review": 8,
}


def short(text: str, n: int = 90) -> str:
    text = " ".join(text.split())
    return text if len(text) <= n else text[: n - 1].rstrip() + "…"


# ---------------------------------------------------------------- input checks

def check_inputs(match: dict, jd: dict, resume: dict) -> list[str]:
    """The three inputs must describe the same resume and job, and every id must exist."""
    try:
        m, j, r = MatchResult.model_validate(match), JDRequirements.model_validate(jd), ResumeProfile.model_validate(resume)
    except Exception as e:  # noqa: BLE001
        return [f"schema: {e}"]
    problems = []
    if m.resume_id != r.resume_id:
        problems.append(f"match is for resume {m.resume_id}, profile is {r.resume_id}")
    if m.job_id != j.job_id:
        problems.append(f"match is for job {m.job_id}, requirements are for {j.job_id}")
    problems += m.check_citations(j, r)
    return problems


# ---------------------------------------------------------------- per job notes

def label(quote: str, words: int = 12) -> str:
    """Short name for a requirement; the full JD text stays in the cited requirement."""
    w = quote.replace("Bonus:", "").split()
    return " ".join(w[:words]) + ("…" if len(w) > words else "")


def job_notes(match: dict, jd: dict, resume: dict, normalizer: Normalizer | None = None) -> list[dict]:
    """All notes for one job, most important first. Each note: type, text, cites, plus a sort key.

    One note per JD line: skill requirements and the capability cut from the same sentence are
    reported together, so the user never reads the same sentence twice. Text is action first."""
    norm = normalizer or Normalizer()
    req = {q["id"]: q for q in jd["requirements"]}
    ev_by_id = {e["id"]: e for e in resume["evidence"]}
    text_of = {e["id"]: e["source_text"] for e in resume["evidence"]}
    text_of.update({e["id"]: e["source_text"] for e in resume["experience"]})
    text_of.update({e["id"]: e["source_text"] for e in resume["education"]})
    notes = []

    def add(key, kind, text, cites):
        notes.append({"_key": PRIORITY[key], "type": kind, "text": text, "cites": list(dict.fromkeys(cites))})

    def quoted(ids):
        shown = [i for i in ids if i in text_of][:1]
        return "; ".join(f'{i} "{short(text_of[i], 60)}"' for i in shown) or "your resume"

    def skill_name(r):
        """For an OR group, the alternative the resume actually shows."""
        alts = req[r["requirement_id"]]["skills_any_of"]
        for alt in alts:
            canon = norm.canonical(alt["raw"])
            for i in r["evidence_ids"]:
                ev = ev_by_id.get(i)
                if ev and (canon in {norm.canonical(x["raw"]) for x in ev["skills"]}
                           or alt["raw"].lower() in ev["source_text"].lower()):
                    return alt["raw"]
        return " or ".join(a["raw"] for a in alts)

    groups: dict[str, list] = {}
    gates = {"not_met": [], "unknown": []}
    unchecked = []
    for r in match["results"]:
        q = req[r["requirement_id"]]
        if r["priority"] == "eligibility":
            if r["status"] in gates:
                gates[r["status"]].append(r)
            continue
        groups.setdefault(q["source_quote"], []).append(r)

    # One eligibility note per card. A blocker makes the conditions still to confirm moot.
    rs, key, lead = ((gates["not_met"], "eligibility_not_met", "Not eligible: ") if gates["not_met"]
                     else (gates["unknown"], "eligibility_unknown", "Please confirm — "))
    if rs:
        reasons = dict.fromkeys(r["reason"].rstrip(". ") for r in rs)
        add(key, "review", lead + "; ".join(reasons) + ".",
            [x for r in rs for x in [r["requirement_id"]] + r["evidence_ids"]])
    if gates["not_met"]:
        groups = {}                                     # not eligible: gap advice for this job is moot

    for quote, rs in groups.items():
        rs = sorted(rs, key=lambda r: r["method"] != "alias")          # skills first, then the rest of the line
        prio = "required" if any(r["priority"] == "required" for r in rs) else "preferred"
        parts, kinds, cites = [], set(), []
        soft = all(r["method"] == "llm" and is_soft(quote) for r in rs)
        for r in rs:
            rid, st, ids = r["requirement_id"], r["status"], r["evidence_ids"]
            if r["method"] == "alias":
                name = skill_name(r)
                if st == "supported":
                    parts.append(f"{name} ✓ ({', '.join(ids[:2])})")
                elif st == "partial" and r["evidence_type"] == "listed_only":
                    kinds.add("reframe")
                    parts.append(f"{name} is only in your skills list → add a bullet that uses it")
                elif st == "partial":
                    kinds.add("reframe")
                    parts.append(f"{name} is used in {quoted(ids)} → the job asks for depth: "
                                 f"add scale or results to a work bullet")
                elif st == "insufficient":
                    kinds.add("build")
                    parts.append(f"{name}: missing")
                cites += [rid] + ids
            else:
                if r["reason"] == NO_JUDGMENT:                      # counted once below, never quoted
                    unchecked.append(r)
                    continue
                if st == "supported":
                    continue
                if st == "partial":
                    kinds.add("reframe")
                    parts.append(f"partly shown in {quoted(ids)}: {r['reason']}")
                elif st == "insufficient":
                    kinds.add("build")
                    parts.append(f"not shown: {r['reason']}")
                elif st == "uncertain" and not soft:
                    kinds.add("review")
                    parts.append(f"unclear from your resume: {r['reason']}")
                elif st == "uncertain":
                    kinds.add("soft")
                cites += [rid] + ids
        if not kinds:
            continue                                                    # everything on this line is supported
        name = label(quote) + (" (nice to have)" if prio == "preferred" else "")
        if kinds == {"soft"}:
            add("soft_review", "review", f"Soft skill, show it in your cover letter or interview: {label(quote, 10)}",
                [r["requirement_id"] for r in rs])
            continue
        kind = "build" if "build" in kinds else "reframe" if "reframe" in kinds else "review"
        add(f"{prio}_{kind}", kind, f"{name} — " + "; ".join(x.rstrip(". ") for x in parts) + ".", cites)

    if unchecked:
        n, prio = len(unchecked), "required" if any(r["priority"] == "required" for r in unchecked) else "preferred"
        add(f"{prio}_review", "review", f"{n} requirement{'s' if n > 1 else ''} could not be checked automatically; "
                                        f"read {'them' if n > 1 else 'it'} in the posting.",
            [r["requirement_id"] for r in unchecked])
    notes.sort(key=lambda n: n["_key"])
    unique = {}                                         # same text twice -> shown once, citing both
    for n in notes:
        first = unique.setdefault(n["text"], n)
        first["cites"] = list(dict.fromkeys(first["cites"] + n["cites"]))
    return list(unique.values())


def required_coverage(match: dict, jd: dict) -> float | None:
    """Share of required, non-soft requirements met: supported = 1, partial = 0.5.
    Soft skills are left out because they never block a recommendation."""
    quote = {q["id"]: q["source_quote"] for q in jd["requirements"]}
    req = [r for r in match["results"] if r["priority"] == "required"
           and not (r["method"] == "llm" and is_soft(quote[r["requirement_id"]]))]
    if not req:
        return None
    got = sum(1.0 if r["status"] == "supported" else 0.5 if r["status"] == "partial" else 0 for r in req)
    return round(got / len(req), 2)


# ---------------------------------------------------------------- across jobs

def _fold_or_groups(entries: dict) -> None:
    """"spark or hadoop" is closed by Spark alone: merge an OR group into a single skill it contains."""
    for key in [k for k in entries if " or " in k]:
        target = next((x for x in key.split(" or ") if x in entries), None)
        if target:
            seen = {(j["job_id"], j["requirement_id"]) for j in entries[target]}
            entries[target] += [j for j in entries[key] if (j["job_id"], j["requirement_id"]) not in seen]
            del entries[key]


def _by_importance(item: dict) -> tuple:
    jobs = item["jobs"]
    req = len({j["job_id"] for j in jobs if j["priority"] == "required"})
    return (-req, -len({j["job_id"] for j in jobs}), item.get("name") or item.get("skill"))


MIN_REACH = 0.5     # a job counts for the cross-job lists only if at least half its required work is covered


def within_reach(match: dict, jd: dict) -> bool:
    """Jobs worth closing gaps for: not ruled out, and required coverage >= MIN_REACH.
    A Data Engineer posting a DS student covers 30% of should not fill her "to build" list."""
    coverage = required_coverage(match, jd)
    return match["summary"]["eligibility"] != "not_met" and coverage is not None and coverage >= MIN_REACH


# Fields of work, not tools: "machine learning: missing" is no advice for a line about ML interviews.
# ponytail: a hand list; a tool/field column in data/aliases.json replaces it.
FIELDS = {"machine learning", "deep learning", "nlp", "llm"}


def named_in(quote: str, idx: SkillIndex) -> dict[str, str]:
    """Skills that a JD line names in its text: canonical name -> the spelling in the line.
    Alias-table spellings, whole words only (the pattern of rules.contains)."""
    found = {}
    for canonical, names in idx.names_of.items():
        for n in names:
            if canonical in FIELDS or n in NO_TEXT_SEARCH or len(n) <= 2:
                continue
            hit = re.search(r"(?<![\w+#])" + re.escape(n) + r"(?![\w+#])", quote, re.I)
            if hit:
                found.setdefault(canonical, hit.group(0))
    return found


def action_if(match: dict, jd: dict, closed: frozenset[str] = frozenset()) -> str:
    """The matcher's action for one job (policy in src/matcher/recommend.py), with the requirements
    in `closed` counted as supported. With nothing closed it must equal the saved action; mark_if_closed
    checks that, because a saved match does not store which results are soft skills."""
    quote = {q["id"]: q["source_quote"] for q in jd["requirements"]}
    results = [dict(r, status="supported") if r["requirement_id"] in closed else r for r in match["results"]]
    if any(r["priority"] == "eligibility" and r["status"] == "not_met" for r in results):
        return "needs_review"
    hard = [r for r in results if r["priority"] == "required"
            and not (r["method"] == "llm" and is_soft(quote[r["requirement_id"]]))]
    for status, action in (("insufficient", "build"), ("uncertain", "needs_review"), ("partial", "reframe")):
        if any(r["status"] == status for r in hard):
            return action
    return "apply"


def mark_if_closed(items: list[dict], pairs: list[tuple[dict, dict]], whole: set[tuple[str, str]]) -> None:
    """Add "if_closed" to a gap's job entries: the job's action if the resume fully showed this gap,
    when that differs from the action now. Only for capability lines (`whole`), where the gap is the
    requirement sentence itself. Named skills get none: a skill read from the text of a longer line may
    not satisfy the line, and a skill requirement that asks for depth or years ("proficiency in SQL")
    stays partly shown after one bullet that uses the skill (rules.match_skill)."""
    by_job = {match["job_id"]: (match, jd) for match, jd in pairs}
    for item in items:
        per_job: dict[str, list[dict]] = {}
        for entry in item["jobs"]:
            per_job.setdefault(entry["job_id"], []).append(entry)
        for job_id, entries in per_job.items():
            ids = frozenset(entry["requirement_id"] for entry in entries)
            match, jd = by_job[job_id]
            now = match["recommendation"]["action"]
            if not all((job_id, i) in whole for i in ids) or action_if(match, jd) != now:
                continue
            then = action_if(match, jd, ids)
            if then != now:
                for entry in entries:
                    entry["if_closed"] = then


def cross_job_gaps(pairs: list[tuple[dict, dict]], normalizer: Normalizer, resume: dict) -> tuple[list[dict], list[dict]]:
    """(show_on_resume, to_build) over the jobs within reach (see within_reach). A job entry also says
    what the job's action would become if the resume showed the gap, when that is known (mark_if_closed).

    show_on_resume: a named skill that is only in the skills section -> add a bullet (nothing to learn).
    to_build: a named skill nowhere in the resume, or a capability the LLM found no evidence for
              (soft skills and degree requirements excluded). Capabilities merge across jobs only
              when the JD text is identical.

    Most JD lines reach the LLM as free text with no skills_any_of. For a line the LLM did not find
    supported, the skills are read from its text, so "Proficiency in SQL" counts as SQL in every job."""
    idx = SkillIndex(resume, normalizer)
    fixes, skills, caps, shared = {}, {}, {}, {}
    whole = set()       # (job_id, requirement_id) of the capability lines: the gap is the whole requirement
    # Names are shown as the resume spells them, else as the first posting does ("SQL", not the table's "sql").
    spelling = {normalizer.canonical(s["raw"]): s["raw"] for s in resume["skills_listed"]}
    for match, jd in pairs:
        if not within_reach(match, jd):
            continue
        req = {q["id"]: q for q in jd["requirements"]}
        for r in match["results"]:
            if r["priority"] == "eligibility":
                continue
            q = req[r["requirement_id"]]
            where = {"job_id": match["job_id"], "requirement_id": r["requirement_id"], "priority": r["priority"]}
            if r["method"] == "alias":
                name = " or ".join(dict.fromkeys(normalizer.canonical(x["raw"]) for x in q["skills_any_of"]))
                for x in q["skills_any_of"]:
                    spelling.setdefault(normalizer.canonical(x["raw"]), x["raw"])
                if r["status"] == "partial" and r["evidence_type"] == "listed_only":
                    fixes.setdefault(name, []).append(where)
                elif r["status"] == "insufficient":
                    skills.setdefault(name, []).append(where)
                continue
            if r["method"] == "llm" and r["status"] != "supported" and not is_soft(q["source_quote"]):
                # ponytail: text search over the alias table, so a skill named only as an example
                # ("e.g. Pandas") counts as asked for. A parser that fills skills_any_of replaces this.
                named = named_in(q["source_quote"], idx)
                unshown = [s for s in named if not idx.bullets_with(s)]
                listed_only = [s for s in unshown if s in idx.listed]
                missing = [s for s in unshown if s not in idx.listed] if r["status"] == "insufficient" else []
                for name in listed_only:
                    fixes.setdefault(name, []).append(where)
                for name in missing:
                    skills.setdefault(name, []).append(where)
                    spelling.setdefault(name, named[name])
                if listed_only or missing:
                    continue                                    # the skill stands for the line: never list both
            if (r["status"] == "insufficient" and q["kind"] == "capability"
                    and not is_soft(q["source_quote"])):       # degrees are not something to "build"
                caps.setdefault(q["source_quote"], []).append(where)
                whole.add((match["job_id"], r["requirement_id"]))
                for other in jd["requirements"]:            # skills cut from the same JD line are judged apart
                    if other["kind"] == "skill" and other["source_quote"] == q["source_quote"]:
                        shared.setdefault(q["source_quote"], set()).update(s["raw"] for s in other["skills_any_of"])
    _fold_or_groups(fixes)
    _fold_or_groups(skills)

    def shown(key: str) -> str:
        return " or ".join(spelling.get(part, part) for part in key.split(" or "))

    show = sorted(({"skill": shown(k), "jobs": v} for k, v in fixes.items()), key=_by_importance)
    build = [{"name": shown(k), "kind": "skill", "jobs": v} for k, v in skills.items()]
    # "Knowledge of SQL and data modeling fundamentals" when SQL itself is fine: say what the gap excludes.
    build += [{"name": label(k, 12) + (f" (besides {', '.join(sorted(shared[k]))})" if k in shared else ""),
               "kind": "capability", "jobs": v} for k, v in caps.items()]
    try:
        mark_if_closed(show + build, pairs, whole)
    except Exception:  # noqa: BLE001  an extra on the plan: it must never fail the report
        traceback.print_exc()
    return show, sorted(build, key=_by_importance)


# ---------------------------------------------------------------- resume lines

def cited_lines(resume: dict, pairs: list[tuple[dict, dict]]) -> tuple[list[dict], list[dict]]:
    """Every resume bullet, and each requirement the matcher marked as supported with the bullets it cited.

    Soft-skill requirements are left out, as in the coverage: almost any bullet is cited for them."""
    lines = [{"id": e["id"], "text": e["source_text"]} for e in resume["evidence"]]
    bullets = {line["id"] for line in lines}
    citations = []
    for match, jd in pairs:
        reqs = {q["id"]: q for q in jd["requirements"]}
        for r in match["results"]:
            ids = [i for i in r["evidence_ids"] if i in bullets]
            quote = reqs[r["requirement_id"]]["source_quote"]
            if r["status"] == "supported" and ids and not is_soft(quote):
                citations.append({"job_id": match["job_id"], "requirement_id": r["requirement_id"],
                                  "priority": r["priority"], "quote": quote, "evidence_ids": ids})
    return lines, citations


# ---------------------------------------------------------------- report

def build_report(resume: dict, pairs: list[tuple[dict, dict]], *, max_notes: int = MAX_NOTES,
                 normalizer: Normalizer | None = None) -> tuple[dict, list[str]]:
    """pairs: (match_result, jd_requirements) for each job. Returns (report, problems)."""
    normalizer = normalizer or Normalizer()
    problems = []
    for match, jd in pairs:
        problems += [f"[{match.get('job_id')}] {p}" for p in check_inputs(match, jd, resume)]
    if problems:
        return {}, problems

    jobs = []
    # Not eligible -> last. Then action (apply first), eligibility met before unknown, then the share of
    # required (non-soft) requirements covered, then the share of preferred ones supported.
    elig_order = {"met": 0, "unknown": 1, "not_met": 2}

    def rank_key(p):
        m, jd = p
        s = m["summary"]
        coverage = required_coverage(m, jd)
        action = "needs_review" if coverage is None else m["recommendation"]["action"]
        return (s["eligibility"] == "not_met", ACTION_ORDER[action],
                elig_order[s["eligibility"]], -(coverage or 0),
                -s["preferred_supported"] / max(1, s["preferred_assessed"]))
    ranked = sorted(pairs, key=rank_key)
    for rank, (match, jd) in enumerate(ranked, 1):
        notes = job_notes(match, jd, resume, normalizer)
        coverage = required_coverage(match, jd)
        jobs.append({
            "job_id": match["job_id"], "rank": rank,
            "action": "needs_review" if coverage is None else match["recommendation"]["action"],
            "eligibility": match["summary"]["eligibility"],
            "required_coverage": coverage,
            "notes": [{k: v for k, v in n.items() if k != "_key"} for n in notes[:max_notes]],
            "more_notes": max(0, len(notes) - max_notes),
        })
    show, build = cross_job_gaps(pairs, normalizer, resume)
    lines, citations = cited_lines(resume, pairs)
    report = {"resume_id": resume["resume_id"], "recommender_version": f"{RECOMMENDER_VERSION}+{normalizer.version}",
              "jobs": jobs, "jobs_within_reach": [m["job_id"] for m, jd in ranked if within_reach(m, jd)],
              "show_on_resume": show, "to_build": build, "resume_lines": lines, "citations": citations}
    problems += validate_report(report, pairs, resume)
    return report, problems


def validate_report(report: dict, pairs: list[tuple[dict, dict]], resume: dict) -> list[str]:
    """Every note cites a real requirement, its type fits that requirement's status, and resume ids exist."""
    try:
        RecommendationReport.model_validate(report)
    except Exception as e:  # noqa: BLE001
        return [f"schema: {e}"]
    fits = {"build": {"insufficient"}, "reframe": {"partial"},
            "review": {"not_met", "unknown", "uncertain"}}
    by_job = {m["job_id"]: {r["requirement_id"]: r["status"] for r in m["results"]} for m, _ in pairs}
    resume_ids = ResumeProfile.model_validate(resume).all_ids()
    problems = []
    for job in report["jobs"]:
        status = by_job[job["job_id"]]
        for n in job["notes"]:
            reqs = [c for c in n["cites"] if c in status]
            if not reqs:
                problems.append(f"[{job['job_id']}] note cites no requirement: {n['text'][:50]}")
            # A note about one JD line may also cite the parts that are fine (e.g. "dbt ✓");
            # at least one cited requirement must fit the note type.
            if reqs and not any(status[c] in fits[n["type"]] for c in reqs):
                problems.append(f"[{job['job_id']}] {', '.join(reqs)}: no cited requirement fits a {n['type']} note")
            problems += [f"[{job['job_id']}] unknown id {c}" for c in n["cites"] if c not in status and c not in resume_ids]
    # Cross-job lists: each entry must point at a real result of the right kind, in a job not ruled out.
    results = {m["job_id"]: {r["requirement_id"]: r for r in m["results"]} for m, _ in pairs}
    quotes = {jd["job_id"]: {q["id"]: q["source_quote"] for q in jd["requirements"]} for _, jd in pairs}
    idx = SkillIndex(resume, Normalizer())

    def listed_only(r, item, j):
        """The alias judge said so, or the LLM did not find the line supported and its text names the skill."""
        return (r["status"] == "partial" and r["evidence_type"] == "listed_only") or (
            r["method"] == "llm" and r["status"] != "supported"
            and idx.norm.canonical(item["skill"]) in named_in(quotes[j["job_id"]][j["requirement_id"]], idx))

    for section, ok in (("show_on_resume", listed_only),
                        ("to_build", lambda r, item, j: r["status"] == "insufficient")):
        for item in report[section]:
            for j in item["jobs"]:
                r = results.get(j["job_id"], {}).get(j["requirement_id"])
                if (r is None or not ok(r, item, j) or j["job_id"] not in report["jobs_within_reach"]
                        or r["priority"] != j["priority"]):
                    problems.append(f"{section}: {item.get('skill') or item.get('name')} wrongly points at "
                                    f"{j['job_id']} {j['requirement_id']}")
    return problems
