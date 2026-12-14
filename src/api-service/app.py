"""Local FastAPI gateway for one resume + independent preferences request."""

from __future__ import annotations

import json
import hashlib
import os
import re
import subprocess
import sys
import traceback
import unicodedata
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "retrieval"))
from retrieve import JDS, JOBS, RERANK_VERSION, load_catalog, project_id, shortlist  # noqa: E402
from catalog import Catalog, load_catalog_release  # noqa: E402
from careergraph_jobs.storage import ObjectStore  # noqa: E402
sys.path.insert(0, str(REPO / "src" / "recommender"))
from recommender import RECOMMENDER_VERSION, build_report  # noqa: E402
from jd_sections import duty_ids  # noqa: E402  (on the path via recommender)
from role_concepts import role_of  # noqa: E402
from skill_predictions import model_summary, related_skills, router as skill_predictions_router  # noqa: E402
from practice import PracticeRequest, practice_skills, practice_turn, unique_skills  # noqa: E402

RUNS = REPO / "runtime" / "runs"
SAMPLE = REPO / "src" / "resume-extractor" / "tests" / "resumes" / "08_dense_ds.txt"
SAMPLE_PROFILE = REPO / "data" / "demo" / "sample_resume_profile.json"
OFFLINE_UPLOAD_MESSAGE = ("This app is running in offline demo mode (no Google Cloud project is configured), "
                          "so it can only use the sample resume. To read your own resume, set GCP_PROJECT_ID "
                          "in .env and sign in with `gcloud auth application-default login`.")
MAX_BYTES = 10 * 1024 * 1024
ROLES = {"DA", "DS", "MLE", "DE"}
LEVELS = {"intern", "campus", "new_grad"}
# Runs processed at the same time in one API process (each run calls the LLM; keep this small).
POOL = ThreadPoolExecutor(max_workers=int(os.getenv("CAREERGRAPH_RUN_WORKERS", "1")))


def match_workers() -> int:
    """Jobs judged by the LLM at the same time within one run (CAREERGRAPH_MATCH_WORKERS, default 6).
    Higher is faster until Vertex answers 429 (too many requests); llm_client then waits and retries."""
    return max(1, int(os.getenv("CAREERGRAPH_MATCH_WORKERS", "6")))
RUN_STORE_ROOT = os.getenv("CAREERGRAPH_RUN_STORE")
RUN_STORE = ObjectStore(RUN_STORE_ROOT) if RUN_STORE_ROOT else None

app = FastAPI(title="CareerGraph demo API")
app.add_middleware(CORSMiddleware, allow_origins=["http://127.0.0.1:5173", "http://localhost:5173"],
                   allow_credentials=False, allow_methods=["GET", "POST"], allow_headers=["*"])
app.include_router(skill_predictions_router)


def offline_mode() -> bool:
    """Offline demo mode: no LLM or embedding calls.

    CAREERGRAPH_OFFLINE=1 forces it; =auto (the Docker Compose default) turns it on only when no
    Google Cloud project is configured, so `docker compose up` works without credentials.
    Unset or 0 keeps the normal cloud-backed pipeline."""
    setting = os.environ.get("CAREERGRAPH_OFFLINE", "").strip().lower()
    if setting in {"1", "true", "yes"}:
        return True
    if setting == "auto":
        try:
            project_id()
        except ValueError:
            return True
    return False


def now() -> str:
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def write_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding="utf-8")
    temp.replace(path)
    if RUN_STORE and path.is_relative_to(RUNS):
        RUN_STORE.write_json(f"resume-runs/{path.relative_to(RUNS).as_posix()}", value, create_only=False)


def state(folder: Path, status: str, stage: str, **extra) -> None:
    write_json(folder / "status.json", {"run_id": folder.name, "status": status,
                                        "stage": stage, "updated_at": now(), **extra})


def command(folder: Path, stage: str, args: list[str]) -> None:
    env = dict(os.environ)
    env["PYTHONIOENCODING"] = "utf-8"
    completed = subprocess.run([sys.executable, *args], cwd=REPO, env=env, text=True,
                               encoding="utf-8", errors="replace", capture_output=True)
    (folder / f"{stage}.log").write_text(completed.stdout + "\n" + completed.stderr, encoding="utf-8")
    if completed.returncode:
        raise RuntimeError(f"{stage} exited with code {completed.returncode}; see {stage}.log")


# ponytail: free-text place list; it misses places it does not name and flags US towns named
# after them (Panama City, FL). Upgrade: a country field from the ingestion pipeline.
NON_US_LOCATIONS = re.compile(
    r"\b(?:India|Hyderabad|United Arab Emirates|Dubai|Abu Dhabi|Colombia|Bogota|Canada|Canadian|Toronto|"
    r"United Kingdom|London|Ireland|Sweden|Stockholm|Norway|Malaysia|Kuala Lumpur|Penang|"
    r"Kazakhstan|Almaty|France|Paris|Bordeaux|Brazil|Sao Paulo|(?<!New )Mexico|Panama|Singapore|"
    r"Asia|China|Korea|Seoul|Cheonan|Spain|Barcelona|Italy|Trento|Czech|Prague|Poland|Lithuania|"
    r"Serbia|Belgrade|Bulgaria|Cyprus|Ukraine)\b", re.I)
NATIONALITY_RESTRICTION = re.compile(
    r"\b(?:Emirati|Saudi|UAE|U\.S\.|US)\s+(?:National|Citizen)(?:s|ship)?\b", re.I)


def posting_warnings(job: dict) -> list[str]:
    warnings = []
    location = job.get("location") or ""
    folded = "".join(c for c in unicodedata.normalize("NFKD", location) if not unicodedata.combining(c))  # São -> Sao
    if NON_US_LOCATIONS.search(folded):
        warnings.append(f"Listed location: {location}. Confirm location and work authorization before applying.")
    if NATIONALITY_RESTRICTION.search(job["title"]):
        warnings.append("The title states a nationality or citizenship restriction; confirm eligibility in the original posting.")
    return warnings


def catalog_rows(catalog: Catalog | None = None):
    return load_catalog(catalog.jobs, catalog.jds) if catalog and catalog.release_id != "legacy_baseline" else load_catalog()


def level_bases(catalog: Catalog | None) -> dict[str, str]:
    """job_id -> level_basis from the release's job_levels.jsonl ("title", "unspecified", ...).

    "unspecified" means the posting states neither a level in its title nor an experience
    minimum, so the pipeline listed it as new_grad by default. Older releases have no file."""
    if catalog is None or catalog.levels is None:
        return {}
    rows = (json.loads(line) for line in catalog.levels.read_text(encoding="utf-8").split("\n") if line.strip())
    return {row["job_id"]: row.get("level_basis") for row in rows}


def related(jd: dict, catalog: Catalog | None = None) -> dict | None:
    """Related skills for one job card, from the postings of the card's catalog.
    The experimental line must never break the matches page."""
    try:
        return related_skills(jd, catalog)
    except Exception:
        traceback.print_exc()
        return None


def skill_model(catalog: Catalog | None = None) -> dict | None:
    """The validation scores of the model behind the "Related skills" lines; None when none is served.
    Like those lines, it must never break the matches page."""
    try:
        return model_summary(catalog)
    except Exception:
        traceback.print_exc()
        return None


PLAN_SIZE = 5

# Older catalogs put pay disclosures under qualifications (e.g. old:29104, R8–R11).
# Match pay headings, rates and ranges, not every mention of money or compensation.
PAY_DISCLOSURE = re.compile(
    r"^\s*(?:\$\s*\d[\d,.]*[kK]?\s*(?:$|[-–—/]|to\b|per\b|USD\b|CAD\b)|"
    r"(?:salary|compensation|pay|other types of pay)\s*:|(?:expected|total|starting|hourly) compensation\b|"
    r"hourly (?:masters |phd )?pay\b|wage notice\b)"
    r"|\b(?:hourly (?:rate|pay|wage)|(?:base|competitive|gross) (?:salary|pay|compensation)|"
    r"compensation and (?:equity|benefits)|compensation offered for this role|base range for this position|"
    r"(?:salary|pay|compensation|wage) (?:ranges?|transparency|for this (?:position|role)))\b", re.I)


def pay_ids(jd: dict) -> set[str]:
    return {r["id"] for r in jd["requirements"] if r.get("priority") != "eligibility"
            and r.get("kind") in {"capability", "qualification"} and PAY_DISCLOSURE.search(r.get("source_quote", ""))}


# Some older postings put employer policies alongside skills. Only exclude clear
# employer notices, not experience in recruiting, pay analysis or transcription.
EMPLOYER_NOTICE = re.compile(
    r"^(?:this posting will be used to fill\b|our use of AI in (?:hiring|recruiting)\b|"
    r"recording (?:&|and) AI transcription\s*:|recruiting impersonation scams?\s*:|"
    r"(?:what success looks like|skills|hours per week|required|preferred|knowledge and skills|"
    r"our commitment to inclusion|general requirements|helpful backgrounds include)\s*:?\s*$|#LI-[\w-]+\s*$|"
    r"at [^,]{1,80}, one of our values is\b|we may use AI tools in our recruiting process\b)", re.I)
INFO_HEADING = re.compile(
    r"(?:why (?:join us|this role(?: matters)?)|what you(?: will|['’]ll) (?:gain|learn(?: more about after you['’]re hired)?)|"
    r"what we['’]ll bring (?:to|for) .{1,50}|what .{1,40} can offer you|AI policy|benefits and perks)[:?]?", re.I)


def excluded_ids(jd: dict, company: str = "") -> set[str]:
    """Older parses keep benefits and onboarding under the preceding qualifications heading."""
    omitted = pay_ids(jd)
    informational = False
    section = None
    for r in jd["requirements"]:
        quote = r.get("source_quote", "").strip("\ufeff\u200b \t\n")
        if section != r.get("section"):
            section, informational = r.get("section"), False
        if INFO_HEADING.fullmatch(quote) or (company and quote.rstrip(":?").casefold() == "why " + company.casefold()):
            informational = True
            omitted.add(r["id"])
            continue
        if re.fullmatch(r"(?:required|preferred|(?:minimum |required )?qualifications|requirements|skills):?", quote, re.I):
            informational = False
            omitted.add(r["id"])
            continue
        # Keep real eligibility conditions, even when they refer to a salary.
        if (r.get("priority") != "eligibility" and (EMPLOYER_NOTICE.search(quote) or (
                informational and r.get("kind") == "capability" and
                not re.search(r"\b(?:must|visa|citizenship|sponsorship|work authorization|on-?site|requires?)\b", quote, re.I)))
                or re.fullmatch(r"in-office requirement statement:\s*", quote, re.I)
                or re.search(r"base salary range for this position\.\s+the position is (?:also )?eligible for equity", quote, re.I)):
            omitted.add(r["id"])
    return omitted


def display_priority(entry: dict, duties: set) -> str:
    """The v6 parser stores responsibilities as preferred. Show them as duties, not nice-to-haves."""
    return "duty" if (entry["job_id"], entry["requirement_id"]) in duties else entry["priority"]


def plan(report: dict, reach: list[str], by_id: dict, duties: set | frozenset = frozenset(), *,
         focused: bool = False, excluded: set | frozenset = frozenset()) -> dict:
    """The recommender's cross-job lists, limited to `reach`: jobs within reach that the cards also trust.

    One entry per job (required wins over preferred, then duty), jobs in rank order, most-required items first.
    A job entry has "action" and "if_closed" when the recommender found that showing this item on the
    resume would change the job's action (recommender.mark_if_closed). Reports without these lists
    give an empty plan. For a single card keep all items and their IDs so the UI can link
    a skill to the exact note without searching the text of the job description."""
    now = {job["job_id"]: job["action"] for job in report["jobs"]}

    def items(section: str) -> list[dict]:
        found = []
        for item in report.get(section, []):
            if item.get("kind") == "capability" and PAY_DISCLOSURE.search(item["name"]):
                continue  # Reports saved before the shortlist was cleaned.
            priority, then = {}, {}
            ids = []
            for where in item["jobs"]:
                if (where["job_id"], where.get("requirement_id")) in excluded:
                    continue
                if focused:
                    if where["job_id"] not in reach:
                        continue
                    ids.append(where["requirement_id"])
                if priority.get(where["job_id"], "duty") == "duty" or where["priority"] == "required":
                    priority[where["job_id"]] = display_priority(where, duties)
                if where.get("if_closed"):
                    then[where["job_id"]] = where["if_closed"]
            jobs = [{"job_id": job_id, "company": by_id[job_id]["company"], "title": by_id[job_id]["title"],
                     "priority": priority[job_id],
                     **({"action": now[job_id], "if_closed": then[job_id]} if job_id in then else {})}
                    for job_id in reach if job_id in priority]
            if jobs:
                found.append({"label": item.get("skill") or item["name"],
                              **({"requirement_ids": ids} if focused else {}),
                              **({"kind": item["kind"]} if "kind" in item else {}),
                              "required_in": sum(job["priority"] == "required" for job in jobs), "jobs": jobs})
        # Equally important items: a named skill before a JD sentence, because it is the more concrete advice.
        return sorted(found, key=lambda entry: (-entry["required_in"], -len(entry["jobs"]),
                                                entry.get("kind") == "capability", entry["label"]))

    return {"within_reach": len(reach), "show_on_resume": items("show_on_resume"), "to_build": items("to_build"),
            "more_show_on_resume": 0, "more_to_build": 0}


def plan_preview(full: dict) -> dict:
    """Keep the overview checklist short without limiting the skills available for practice."""
    preview = full.copy()
    for section in ("show_on_resume", "to_build"):
        preview[section] = full[section][:PLAN_SIZE]
        preview["more_" + section] = len(full[section]) - len(preview[section])
    return preview


def resume_lines(report: dict, cards: list[dict], duties: set) -> dict | None:
    """The recommender's resume lines and citations for the "Your resume" tab, with every checked job
    in card order. None for a report without resume lines (an older report, or a resume with no bullets)."""
    if not report.get("resume_lines"):
        return None
    order = {card["job_id"]: i for i, card in enumerate(cards)}
    # The parser can produce multiple skill checks from the same sentence.
    # Only merge entries when their job, sentence, priority and evidence agree.
    citations = {}
    for c in sorted(report.get("citations", []), key=lambda c: order[c["job_id"]]):
        priority = display_priority(c, duties)
        key = (c["job_id"], c["quote"], priority, tuple(sorted(c["evidence_ids"])))
        citations[key] = {"job_id": c["job_id"], "quote": c["quote"], "priority": priority,
                          "lines": c["evidence_ids"]}
    return {"lines": report["resume_lines"],
            "jobs": [{"job_id": card["job_id"], "company": card["company"], "title": card["title"]} for card in cards],
            "cites": list(citations.values())}


CARDS = 8


def company_key(name: str | None) -> str:
    return re.sub(r"[\W_]+", " ", (name or "").lower()).strip()


def one_per_company(cards: list[dict], n: int = CARDS) -> list[dict]:
    """The first n cards, at most one per company: eight Accenture roles are one lead, not eight."""
    seen, out = set(), []
    for card in cards:
        key = company_key(card["company"])
        if key not in seen:
            seen.add(key)
            out.append(card)
        if len(out) == n:
            break
    return out


def has_required_lines(jd: dict) -> bool:
    return any(req["priority"] == "required" for req in jd["requirements"])


def view(report: dict, catalog: Catalog | None = None) -> dict:
    """Join internal report IDs with job metadata and guard uncertain recommendations."""
    jobs, jds = catalog_rows(catalog)
    by_id = {job["job_id"]: job for job in jobs}
    bases = level_bases(catalog)
    cards, trusted = [], set()
    duties, duty_only = set(), set()
    excluded = set()
    for advice in report["jobs"]:
        job = by_id[advice["job_id"]]
        jd = jds[advice["job_id"]]
        omitted = excluded_ids(jd, job.get("company"))
        if omitted:
            excluded.update((job["job_id"], rid) for rid in omitted)
            jd = {**jd, "requirements": [r for r in jd["requirements"] if r["id"] not in omitted]}
        has_required = has_required_lines(jd)
        ids = duty_ids(jd)
        duties.update((job["job_id"], rid) for rid in ids)
        on_duties = not has_required and bool(ids)    # judged on "What you'll do" instead
        assessable = (has_required or on_duties) and advice["required_coverage"] is not None
        warnings = posting_warnings(job)
        restricted = bool(NATIONALITY_RESTRICTION.search(job["title"]))
        if on_duties:
            duty_only.add(job["job_id"])
            warnings.append("This posting lists no explicit requirements; coverage is measured on its responsibilities.")
        if not assessable:
            warnings.append("We couldn’t score the requirements. Check the original posting before applying.")
        elif not restricted:
            trusted.add(job["job_id"])
        extra = [n for n in advice.get("additional_notes", []) if omitted.isdisjoint(n.get("cites", []))]
        cards.append({"job_id": job["job_id"], "rank": advice["rank"],
                      "snapshot_id": job["snapshot_id"],
                      "company": job["company"], "title": job["title"],
                      "location": job.get("location"), "url": job["source"]["url"],
                      "role_family": job["role_family"], "level": job["level"],
                      "level_basis": bases.get(job["job_id"]),
                      "action": "needs_review" if not assessable or restricted else advice["action"],
                      "eligibility": "unknown" if restricted and advice["eligibility"] == "met" else advice["eligibility"],
                      "required_coverage": advice["required_coverage"] if assessable else None,
                      "match_score": advice.get("match_score") if assessable else None,
                      "notes": [note for note in advice["notes"] if omitted.isdisjoint(note.get("cites", []))],
                      "additional_notes": extra,
                      "more_notes": len(extra) if "additional_notes" in advice else advice["more_notes"],
                      "listed_skills": list(dict.fromkeys(
                          skill["raw"] for req in jd["requirements"] if req.get("kind") == "skill"
                          for skill in req.get("skills_any_of") or [])),
                      "related_skills": related(jd, catalog),
                      "quality_warning": " ".join(warnings) or None})
    # Jobs judged on stated requirements first; a posting with no requirements is scored on its
    # duties, which reads higher than it is, so it follows them (same action, lower place).
    cards.sort(key=lambda item: (item["action"] == "needs_review", item["job_id"] in duty_only, item["rank"]))
    resume = resume_lines(report, cards, duties)
    reach = [job_id for job_id in report.get("jobs_within_reach", []) if job_id in trusted]
    full = plan(report, reach, by_id, duties, excluded=excluded)
    skills = practice_skills(full, cards, overview=True)
    cards = one_per_company(cards)
    for card in cards:
        job_id = card["job_id"]
        card["plan"] = plan(report, [job_id] if job_id in reach else [], by_id, duties, focused=True, excluded=excluded)
        # A report note abbreviates the posting. Keep the exact cited requirement for its disclosure.
        requirements = {r["id"]: r["source_quote"] for r in jds[job_id]["requirements"] if r.get("source_quote")}
        for section in ("notes", "additional_notes"):
            for i, note in enumerate(card[section]):
                quotes = list(dict.fromkeys(requirements[c] for c in note.get("cites", []) if c in requirements))
                if quotes and note.get("text"):
                    card[section][i] = {**note, "quotes": quotes}
    return {"resume_id": report["resume_id"], "recommender_version": report.get("recommender_version"),
            "total_matched": len(report["jobs"]),
            "showing": len(cards), "phase": "complete", "jobs": cards, "plan": plan_preview(full),
            "practice_skills": skills,
            "skill_model": skill_model(catalog) if cards else None, "resume": resume}


def preliminary(retrieval: dict, catalog: Catalog | None = None) -> dict:
    """Retrieval candidates only: no eligibility or match claim before detailed matching."""
    jobs, _ = catalog_rows(catalog)
    by_id = {job["job_id"]: job for job in jobs}
    bases = level_bases(catalog)
    cards = []
    for rank, job_id in enumerate(retrieval["job_ids"], 1):
        job = by_id[job_id]
        warnings = posting_warnings(job)
        cards.append({"job_id": job_id, "rank": rank, "company": job["company"],
                      "title": job["title"], "location": job.get("location"),
                      "url": job["source"]["url"], "role_family": job["role_family"],
                      "level": job["level"], "level_basis": bases.get(job_id), "action": "preliminary",
                      "eligibility": None, "required_coverage": None,
                      "notes": [], "more_notes": 0, "quality_warning": " ".join(warnings) or None})
    shown = one_per_company(cards)
    return {"phase": "preliminary", "pool_count": retrieval["pool_count"],
            "candidate_count": len(cards), "showing": len(shown), "jobs": shown}


def retrieval_mode() -> str:
    if offline_mode():
        return f"{RERANK_VERSION}+offline"
    if os.environ.get("RETRIEVAL_DATABASE_URL"):
        from chunk_store import VERSION
        return f"{RERANK_VERSION}+{VERSION}"
    return RERANK_VERSION


def saved_run(content: bytes, preferences: dict) -> str | None:
    """Replay an exact completed local request when the job snapshot is still current."""
    if not RUNS.exists():
        return None
    wanted = hashlib.sha256(content).digest()
    catalog_time = max(JOBS.stat().st_mtime, JDS.stat().st_mtime)
    for folder in sorted(RUNS.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
        if not folder.is_dir() or not (folder / "report.json").exists():
            continue
        try:
            status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
            prior = json.loads((folder / "preferences.json").read_text(encoding="utf-8"))
            mode_file = folder / "retrieval_mode.json"
            mode = json.loads(mode_file.read_text(encoding="utf-8"))["mode"] if mode_file.exists() else RERANK_VERSION
            version = json.loads((folder / "report.json").read_text(encoding="utf-8")).get("recommender_version", "")
            if status["status"] != "complete" or prior != preferences \
                    or mode != retrieval_mode() or version.split("+")[0] != RECOMMENDER_VERSION \
                    or (folder / "report.json").stat().st_mtime < catalog_time:
                continue
            resume_file = next(folder.glob("resume.*"))
            if hashlib.sha256(resume_file.read_bytes()).digest() == wanted:
                # Invalidate older scores that included employer notices as requirements.
                shortlist_file = folder / "shortlist.jsonl"
                if shortlist_file.exists() and any(
                    excluded_ids(json.loads(line)) for line in shortlist_file.read_text(encoding="utf-8").splitlines() if line.strip()
                ):
                    continue
                return folder.name
        except (OSError, ValueError, StopIteration, KeyError):
            continue
    return None


def partial_result(folder: Path, catalog: Catalog | None = None) -> dict | None:
    """Build a provisional report from finished per-job matches only."""
    matches_dir = folder / "matches"
    match_files = sorted(path for path in matches_dir.glob("*.json") if path.name != "ranking.json")
    if not match_files:
        return None
    resume = json.loads((folder / "profile" / "resume_profile.json").read_text(encoding="utf-8"))
    jds = {row["job_id"]: row for line in (folder / "shortlist.jsonl").read_text(encoding="utf-8").split("\n")
           if line.strip() for row in [json.loads(line)]}
    matches = [json.loads(path.read_text(encoding="utf-8")) for path in match_files]
    report, problems = build_report(resume, [(match, jds[match["job_id"]]) for match in matches])
    if problems:
        return None
    result = view(report, catalog)
    result["phase"] = "partial"
    result["candidate_count"] = json.loads((folder / "preliminary.json").read_text(encoding="utf-8"))["candidate_count"]
    return result


def process(folder: Path, input_name: str, preferences: dict, catalog: Catalog | None = None) -> None:
    try:
        offline = offline_mode()
        state(folder, "running", "resume_parsing")
        resume_path = folder / input_name
        profile_dir = folder / "profile"
        if offline:
            # The demo profile is the sample resume, already structured; no LLM call.
            if input_name != "resume.txt":
                raise RuntimeError(OFFLINE_UPLOAD_MESSAGE)
            demo = json.loads(SAMPLE_PROFILE.read_text(encoding="utf-8"))
            write_json(profile_dir / "resume_profile.json", {**demo, "resume_id": folder.name})
        else:
            command(folder, "resume_parsing", [str(REPO / "src" / "resume-extractor" / "extract.py"),
                                               str(resume_path), "--resume-id", folder.name,
                                               "--out", str(profile_dir)])
        profile = json.loads((profile_dir / "resume_profile.json").read_text(encoding="utf-8"))

        state(folder, "running", "retrieval")
        catalog = catalog or load_catalog_release()
        retrieval = shortlist(profile, preferences, index_path=catalog.vectors,
                              jobs_path=catalog.jobs, jds_path=catalog.jds, offline=offline)
        write_json(folder / "retrieval.json", retrieval)
        write_json(folder / "preliminary.json", preliminary(retrieval, catalog))
        chosen = set(retrieval["job_ids"])
        if not chosen:
            empty = {"resume_id": profile["resume_id"], "recommender_version": RECOMMENDER_VERSION,
                     "jobs": [], "jobs_within_reach": [],
                     "show_on_resume": [], "to_build": []}
            write_json(folder / "report.json", empty)
            write_json(folder / "result.json", view(empty, catalog))
            state(folder, "complete", "complete", pool_count=0, candidate_count=0)
            return
        job_rows = {j["job_id"]: j for j in json.loads(catalog.jobs.read_text(encoding="utf-8"))}
        selected_jds = []
        for line in catalog.jds.read_text(encoding="utf-8").split("\n"):
            if line.strip():
                jd = json.loads(line)
                if jd["job_id"] in chosen:
                    job = job_rows.get(jd["job_id"], {})
                    omitted = excluded_ids(jd, job.get("company"))
                    jd["requirements"] = [r for r in jd["requirements"] if r["id"] not in omitted]
                    # What the posting is scored as (core skills differ by role): docs/MATCHING_POLICY.md
                    jd["role"] = role_of(job.get("role_family"), job.get("title", ""), jd["requirements"])
                    selected_jds.append(jd)
        shortlist_path = folder / "shortlist.jsonl"
        shortlist_path.write_text("\n".join(json.dumps(j, ensure_ascii=False) for j in selected_jds) + "\n",
                                  encoding="utf-8")

        state(folder, "running", "matching", pool_count=retrieval["pool_count"],
              candidate_count=len(chosen))
        matches = folder / "matches"
        match_args = [str(REPO / "src" / "matcher" / "match.py"),
                      "--resume", str(profile_dir / "resume_profile.json"),
                      "--preferences", str(folder / "preferences.json"),
                      "--jobs", str(catalog.jobs), "--jd", str(shortlist_path),
                      "--out", str(matches), "--workers", str(match_workers())]
        if offline:
            match_args.append("--offline")  # LLM-routed requirements are reported as not checked
        if "context" in retrieval:
            context_path = folder / "context.json"
            write_json(context_path, retrieval["context"])
            match_args += ["--context", str(context_path)]
        command(folder, "matching", match_args)

        state(folder, "running", "recommendation", pool_count=retrieval["pool_count"],
              candidate_count=len(chosen))
        command(folder, "recommendation", [str(REPO / "src" / "recommender" / "report.py"),
                                           "--resume", str(profile_dir / "resume_profile.json"),
                                           "--matches", str(matches), "--jd", str(shortlist_path),
                                           "--out", str(folder / "report.json")])
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        write_json(folder / "result.json", view(report, catalog))
        state(folder, "complete", "complete", pool_count=retrieval["pool_count"],
              candidate_count=len(chosen), matched_count=len(report["jobs"]))
    except Exception as exc:  # Keep the upload route responsive; details stay in local logs.
        (folder / "error.log").write_text(traceback.format_exc(), encoding="utf-8")
        print(f"run {folder.name} failed:\n{traceback.format_exc()}", file=sys.stderr)  # kubectl logs
        state(folder, "failed", "failed", message=str(exc))


@app.get("/health")
def health() -> dict:
    return {"ok": True, "api_version": "progressive-v1", "mode": "offline" if offline_mode() else "online"}


@app.get("/catalog")
def catalog_info() -> dict:
    """Which job catalog new requests will use: the repository baseline or a pinned release."""
    try:
        catalog = load_catalog_release()
        jobs, _ = catalog_rows(catalog)
    except Exception as exc:  # e.g. no access to the configured store
        raise HTTPException(503, f"Job catalog is unavailable: {str(exc)[:200]}") from exc
    counts: dict[str, dict[str, int]] = {}
    for job in jobs:
        by_level = counts.setdefault(job["role_family"], {})
        by_level[job["level"]] = by_level.get(job["level"], 0) + 1
    return {"release_id": catalog.release_id,
            "source": "repository baseline" if catalog.release_id == "legacy_baseline" else "release store",
            "job_count": len(jobs), "counts": counts}


@app.post("/runs", status_code=202)
async def start(resume_file: UploadFile | None = File(None),
                sample_resume: bool = Form(False),
                role_families: list[str] = Form([]), levels: list[str] = Form([]),
                fresh: bool = Form(False)) -> dict:
    if bool(resume_file) == sample_resume:
        raise HTTPException(422, "Choose exactly one resume file or the sample resume")
    if not role_families or not levels or len(role_families) != len(set(role_families)) \
            or len(levels) != len(set(levels)) or set(role_families) - ROLES or set(levels) - LEVELS:
        raise HTTPException(422, "Choose valid, nonduplicate roles and levels")
    if not sample_resume and offline_mode():
        raise HTTPException(422, OFFLINE_UPLOAD_MESSAGE)
    if sample_resume:
        name, content = "sample_resume.txt", SAMPLE.read_bytes()
    else:
        name = Path(resume_file.filename or "").name
        if Path(name).suffix.lower() not in {".pdf", ".docx"}:
            raise HTTPException(422, "Upload a PDF or DOCX file")
        content = await resume_file.read(MAX_BYTES + 1)
        if name.lower().endswith(".pdf") and not content.startswith(b"%PDF"):
            raise HTTPException(422, "The PDF file is invalid")
        if name.lower().endswith(".docx") and not content.startswith(b"PK"):
            raise HTTPException(422, "The DOCX file is invalid")
    if not content or len(content) > MAX_BYTES:
        raise HTTPException(422, "Resume must be nonempty and at most 10 MB")
    preferences = {"role_families": role_families, "levels": levels}
    catalog = load_catalog_release()
    if not fresh and catalog.release_id == "legacy_baseline" and RUN_STORE is None:
        existing = saved_run(content, preferences)
        if existing:
            return {"run_id": existing, "status": "complete", "reused": True}
    run_id = uuid.uuid4().hex
    suffix = Path(name).suffix.lower()
    input_name = "resume" + suffix
    if RUN_STORE:
        RUN_STORE.write_bytes(f"resume-runs/{run_id}/{input_name}", content)
        RUN_STORE.write_json(f"resume-runs/{run_id}/preferences.json", preferences)
        RUN_STORE.write_json(f"resume-runs/{run_id}/request.json",
                             {"run_id": run_id, "input_name": input_name, "release_id": catalog.release_id})
        RUN_STORE.write_json(f"resume-runs/{run_id}/status.json",
                             {"run_id": run_id, "status": "queued", "stage": "queued", "updated_at": now()})
        if not os.getenv("CAREERGRAPH_TASKS_QUEUE"):
            # Kubernetes: several API pods share one run store. This pod does the work; every
            # status and result file it writes is mirrored to the store (write_json), so a poll
            # that lands on any other pod reads the same state.
            folder = RUNS / run_id
            folder.mkdir(parents=True)
            (folder / input_name).write_bytes(content)
            write_json(folder / "preferences.json", preferences)
            write_json(folder / "release.json", {"release_id": catalog.release_id})
            write_json(folder / "retrieval_mode.json", {"mode": retrieval_mode()})
            POOL.submit(process, folder, input_name, preferences, catalog)
            return {"run_id": run_id, "status": "queued", "release_id": catalog.release_id}
        try:
            from google.cloud import tasks_v2
            worker_url = os.environ["CAREERGRAPH_WORKER_URL"].rstrip("/")
            queue = os.environ["CAREERGRAPH_TASKS_QUEUE"]
            service_account = os.environ["CAREERGRAPH_TASKS_SA"]
            tasks_v2.CloudTasksClient().create_task(parent=queue, task={"http_request": {
                "http_method": tasks_v2.HttpMethod.POST,
                "url": f"{worker_url}/process/{run_id}",
                "oidc_token": {"service_account_email": service_account, "audience": worker_url},
            }})
        except Exception as exc:
            RUN_STORE.write_json(f"resume-runs/{run_id}/status.json",
                                 {"run_id": run_id, "status": "dispatch_failed", "stage": "queued",
                                  "updated_at": now(), "message": str(exc)[:200]}, create_only=False)
            raise HTTPException(503, "Could not queue resume processing") from exc
        return {"run_id": run_id, "status": "queued", "release_id": catalog.release_id}
    folder = RUNS / run_id
    folder.mkdir(parents=True)
    (folder / input_name).write_bytes(content)
    write_json(folder / "preferences.json", preferences)
    write_json(folder / "release.json", {"release_id": catalog.release_id})
    write_json(folder / "retrieval_mode.json", {"mode": retrieval_mode()})
    state(folder, "queued", "queued")
    POOL.submit(process, folder, input_name, preferences, catalog)
    return {"run_id": run_id, "status": "queued"}


def run_folder(run_id: str) -> Path:
    if not re_full_run_id(run_id):
        raise HTTPException(404, "Run not found")
    folder = RUNS / run_id
    if not (folder / "status.json").exists():
        raise HTTPException(404, "Run not found")
    return folder


def re_full_run_id(value: str) -> bool:
    return len(value) == 32 and all(char in "0123456789abcdef" for char in value)


@app.get("/runs/{run_id}")
def get_run(run_id: str) -> dict:
    if RUN_STORE:
        if not re_full_run_id(run_id) or not RUN_STORE.exists(f"resume-runs/{run_id}/status.json"):
            raise HTTPException(404, "Run not found")
        return RUN_STORE.read_json(f"resume-runs/{run_id}/status.json")
    return json.loads((run_folder(run_id) / "status.json").read_text(encoding="utf-8"))


@app.get("/runs/{run_id}/result")
def get_result(run_id: str) -> dict:
    result = read_result(run_id)
    if result.get("phase") == "complete" and result.get("plan"):
        if "practice_skills" not in result:  # Older cloud results only have the displayed cards and plan.
            result["practice_skills"] = practice_skills(result["plan"], result["jobs"], overview=True)
        else:
            result["practice_skills"] = unique_skills(result["practice_skills"], result["plan"])
        for job in result["jobs"]:
            # Cloud results saved before per-job plans still have card notes and listed skills.
            if "plan" not in job:
                job["plan"] = {
                    section: [{**item, "jobs": [where], "required_in": int(where["priority"] == "required")}
                              for item in result["plan"].get(section, []) for where in item.get("jobs", [])
                              if where["job_id"] == job["job_id"]]
                    for section in ("show_on_resume", "to_build")
                }
            job["practice_skills"] = practice_skills(job["plan"], [job])
    return result


def read_result(run_id: str) -> dict:
    if RUN_STORE:
        if not re_full_run_id(run_id) or not RUN_STORE.exists(f"resume-runs/{run_id}/status.json"):
            raise HTTPException(404, "Run not found")
        for name in ("result.json", "preliminary.json"):
            key = f"resume-runs/{run_id}/{name}"
            if RUN_STORE.exists(key):
                result = RUN_STORE.read_json(key)
                if result.get("plan"):  # Older cloud results already contain a rendered plan.
                    plan_items = result["plan"].get("to_build", [])
                    result["plan"]["to_build"] = [item for item in plan_items if item.get("kind") != "capability"
                                                  or not PAY_DISCLOSURE.search(item["label"])]
                return result
        raise HTTPException(409, "Candidates are not ready")
    folder = run_folder(run_id)
    release_file = folder / "release.json"
    release_id = json.loads(release_file.read_text(encoding="utf-8"))["release_id"] if release_file.exists() else None
    catalog = load_catalog_release(release_id)
    status = json.loads((folder / "status.json").read_text(encoding="utf-8"))
    if status["status"] == "complete":
        report = json.loads((folder / "report.json").read_text(encoding="utf-8"))
        return view(report, catalog)
    if status["stage"] in {"matching", "recommendation"}:
        partial = partial_result(folder, catalog)
        if partial:
            return partial
    if (folder / "preliminary.json").exists():
        return json.loads((folder / "preliminary.json").read_text(encoding="utf-8"))
    raise HTTPException(409, "Candidates are not ready")


@app.post("/runs/{run_id}/practice")
def practice(run_id: str, request: PracticeRequest) -> dict:
    return practice_turn(request, get_result(run_id), offline_mode())
