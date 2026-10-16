"""Turn per-requirement results into a summary, one action, and notes. All code, no LLM.

Policy (agreed with the team, PPT slide 13):
  1. eligibility not_met                -> needs_review  (a degree cannot be "built" quickly)
  2. a required technical gap           -> build
  3. a required technical uncertain     -> needs_review
  4. a required result is partial       -> reframe
  5. otherwise                          -> apply
Soft skills never block (they are hard to show on a resume), and an eligibility "unknown"
never blocks (decision 3A): both become notes for the user to check.
"""

from __future__ import annotations

ACTION_ORDER = {"apply": 0, "reframe": 1, "needs_review": 2, "build": 3}


def summarize(results: list, requirements: list[dict]) -> dict:
    elig = [r for r in results if r.priority == "eligibility"]
    if any(r.status == "not_met" for r in elig):
        eligibility = "not_met"
    elif any(r.status == "unknown" for r in elig):
        eligibility = "unknown"
    else:
        eligibility = "met"
    req = [r for r in results if r.priority == "required"]
    pref = [r for r in results if r.priority == "preferred"]
    return {
        "eligibility": eligibility,
        "required_supported": sum(r.status == "supported" for r in req),
        "required_assessed": len(req),
        "preferred_supported": sum(r.status == "supported" for r in pref),
        "preferred_assessed": len(pref),
        "unresolved_requirements": [q["id"] for q in requirements if q["status"] == "unresolved"],
    }


def short(quote: str, n: int = 90) -> str:
    return quote if len(quote) <= n else quote[: n - 1].rstrip() + "…"


def recommend(results: list, requirements: list[dict]) -> dict:
    quote = {q["id"]: q["source_quote"] for q in requirements}
    req = [r for r in results if r.priority == "required"]
    hard = [r for r in req if not r.soft]
    notes = []

    for r in results:
        if r.priority == "eligibility" and r.status == "not_met":
            notes.append(("review", f"Not eligible: {r.reason}", [r.requirement_id]))
        elif r.priority == "eligibility" and r.status == "unknown":
            notes.append(("review", f"Please confirm yourself: \"{short(quote[r.requirement_id])}\" ({r.reason})",
                          [r.requirement_id] + r.evidence_ids))
    for r in req:
        if r.status == "insufficient" and not r.soft:
            notes.append(("build", f"Gap: \"{short(quote[r.requirement_id])}\". Build or add evidence for it.",
                          [r.requirement_id]))
        elif r.status == "partial" and r.evidence_type == "listed_only":
            notes.append(("reframe", f"{r.reason} Add a bullet showing how you used it "
                                     f"(\"{short(quote[r.requirement_id])}\").", [r.requirement_id]))
        elif r.status == "partial" and r.method == "llm":
            notes.append(("reframe", f"Partly shown in {', '.join(r.evidence_ids)} for "
                                     f"\"{short(quote[r.requirement_id])}\": {r.reason}",
                          [r.requirement_id] + r.evidence_ids))
        elif r.status == "partial":
            notes.append(("reframe", f"{r.reason} Make the depth visible for \"{short(quote[r.requirement_id])}\": "
                                     f"expand {', '.join(r.evidence_ids) or 'a bullet'} with scope and results.",
                          [r.requirement_id] + r.evidence_ids))
        elif r.status == "uncertain" and not r.soft:
            notes.append(("review", f"Could not decide: \"{short(quote[r.requirement_id])}\". {r.reason}",
                          [r.requirement_id] + r.evidence_ids))
        elif r.status in ("uncertain", "insufficient") and r.soft:
            notes.append(("review", f"Soft skill, show it in your cover letter or interview: "
                                    f"\"{short(quote[r.requirement_id])}\"", [r.requirement_id]))
    for r in results:
        if r.priority == "preferred" and r.status == "insufficient" and not r.soft:
            notes.append(("build", f"Nice to have: \"{short(quote[r.requirement_id])}\"", [r.requirement_id]))

    if any(r.priority == "eligibility" and r.status == "not_met" for r in results):
        action = "needs_review"
    elif any(r.status == "insufficient" for r in hard):
        action = "build"
    elif any(r.status == "uncertain" for r in hard):
        action = "needs_review"
    elif any(r.status == "partial" for r in hard):
        action = "reframe"
    else:
        action = "apply"
    return {"action": action, "notes": [{"type": t, "text": x, "cites": c} for t, x, c in notes]}


def score(match: dict) -> tuple:
    """Sort key for ranking jobs: action, then eligibility, then required coverage, then preferred coverage."""
    s = match["summary"]
    partial = {r["requirement_id"] for r in match["results"] if r["status"] == "partial"}
    req_ids = [r for r in match["results"] if r["priority"] == "required"]
    req_cov = (s["required_supported"] + 0.5 * sum(r["requirement_id"] in partial for r in req_ids)) / max(1, s["required_assessed"])
    pref_cov = s["preferred_supported"] / max(1, s["preferred_assessed"])
    elig = {"met": 0, "unknown": 1, "not_met": 2}[s["eligibility"]]
    return (ACTION_ORDER[match["recommendation"]["action"]], elig, -req_cov, -pref_cov)
