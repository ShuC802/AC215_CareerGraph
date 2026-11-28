"""Collect current official ATS JD fields for screened CareerGraph jobs.

This is source retrieval, not JD requirement parsing or a completeness guarantee.
New or changed jobs, unresolved jobs, and cached jobs older than seven days
call ATS APIs.
"""

from __future__ import annotations

import json
import re
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from html import unescape
from html.parser import HTMLParser
from urllib.error import HTTPError, URLError
from urllib.parse import quote, unquote
from urllib.request import Request, urlopen

from .contract import sha256
from .ingest import jsonl, read_jsonl
from .storage import ObjectStore


REGISTRY_URL = "https://raw.githubusercontent.com/jasperrrliu-ui/job-search/main/config/companies.json"
SUPPORTED = {"greenhouse", "ashby", "lever", "smartrecruiters", "workday"}
# Providers fetched one posting per request (no complete board endpoint).
PER_POSTING = {"smartrecruiters", "workday"}
MIN_CHARS = 300
MIN_WORDS = 50
MAX_CACHE_AGE_DAYS = 7
MAX_WORKERS = 5


class _TextExtractor(HTMLParser):
    BREAK_TAGS = {"p", "div", "li", "ul", "ol", "br", "h1", "h2", "h3", "h4", "h5", "h6"}

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.parts: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in self.BREAK_TAGS:
            self.parts.append("\n")

    def handle_endtag(self, tag: str) -> None:
        if tag in self.BREAK_TAGS:
            self.parts.append("\n")

    def handle_data(self, data: str) -> None:
        self.parts.append(data)


def plain(value: object) -> str:
    if not value:
        return ""
    parser = _TextExtractor()
    parser.feed(str(value))
    lines = [re.sub(r"\s+", " ", unescape(line)).strip()
             for line in "".join(parser.parts).splitlines()]
    return "\n".join(line for line in lines if line)


def source_text(provider: str, posting: dict) -> tuple[str, list[str]]:
    """Join every JD field used by the official posting API."""
    if provider == "greenhouse":
        value = posting.get("content")
        return plain(value), ["content"] if value else []
    if provider == "ashby":
        value = posting.get("descriptionHtml") or posting.get("descriptionPlain")
        field = "descriptionHtml" if posting.get("descriptionHtml") else "descriptionPlain"
        return plain(value), [field] if value else []
    if provider == "lever":
        parts: list[str] = []
        fields: list[str] = []
        for field, fallback in (
            ("descriptionPlain", "description"),
            ("additionalPlain", "additional"),
            ("salaryDescriptionPlain", "salaryDescription"),
        ):
            if field == "additionalPlain":
                for item in posting.get("lists") or []:
                    section = "\n".join(filter(None, (plain(item.get("text")), plain(item.get("content")))))
                    if section:
                        parts.append(section)
                        fields.append("lists")
            value = posting.get(field) or posting.get(fallback)
            if value:
                parts.append(plain(value))
                fields.append(field if posting.get(field) else fallback)
        return "\n\n".join(filter(None, parts)), fields
    if provider == "workday":
        info = posting.get("jobPostingInfo") or {}
        parts, fields = [], []
        if info.get("timeType"):
            parts.append(f"Employment type: {plain(info['timeType'])}")
            fields.append("jobPostingInfo.timeType")
        body = plain(info.get("jobDescription"))
        if body:
            parts.append(body)
            fields.append("jobPostingInfo.jobDescription")
        return "\n".join(parts), fields
    if provider == "smartrecruiters":
        sections = (posting.get("jobAd") or {}).get("sections") or {}
        parts = []
        fields = []
        for name, section in sections.items():
            body = plain((section or {}).get("text"))
            if body:
                parts.append(f"{name}\n{body}")
                fields.append(f"jobAd.sections.{name}")
        return "\n\n".join(parts), fields
    raise ValueError(f"Unsupported ATS provider: {provider}")


def _get_json(url: str):
    for attempt in range(3):
        try:
            request = Request(url, headers={"User-Agent": "careergraph/0.1", "Accept": "application/json"})
            with urlopen(request, timeout=35) as response:
                return json.load(response)
        except (HTTPError, URLError, TimeoutError) as error:
            if isinstance(error, HTTPError) and error.code not in {429, 500, 502, 503, 504}:
                raise
            if attempt == 2:
                raise
            time.sleep(1.5 * (attempt + 1))


def posting_key(job: dict) -> str | None:
    """The ID the provider's API answers to: Workday detail pages are addressed by
    listing path; every other provider by its posting/requisition ID."""
    if job["source"]["ats"] == "workday":
        return job["source"].get("source_listing_id")
    return job["source"]["source_job_id"]


WORKDAY_HOST = re.compile(r"[a-z0-9-]+(?:\.[a-z0-9-]+)*\.myworkdayjobs\.com")
WORKDAY_NAME = re.compile(r"[A-Za-z0-9_-]+")


def workday_detail_url(source: dict, listing_path: str) -> str:
    """Official Workday CXS detail endpoint; refuses registry values that are not plain names."""
    host, tenant, site = (str(source.get(key) or "") for key in ("host", "tenant", "site"))
    if not WORKDAY_HOST.fullmatch(host) or not WORKDAY_NAME.fullmatch(tenant) or not WORKDAY_NAME.fullmatch(site):
        raise ValueError("Workday registry source needs a myworkdayjobs.com host, tenant and site")
    if not listing_path.startswith("/") or ".." in listing_path:
        raise ValueError("Workday listing path must be an absolute posting path")
    return f"https://{host}/wday/cxs/{tenant}/{site}{quote(listing_path, safe='/')}"


def fetch_board(provider: str, token: str, wanted: set[str], source: dict | None = None) -> dict[str, dict]:
    """Fetch one board, or one detail endpoint per SmartRecruiters or Workday posting."""
    if provider == "workday":
        if len(wanted) != 1 or source is None:
            raise ValueError("Workday detail fetch needs one listing path and its registry source")
        path = next(iter(wanted))
        try:
            return {path: _get_json(workday_detail_url(source, path))}
        except HTTPError as error:
            if error.code in {404, 410}:
                return {}  # the posting is no longer published
            raise
    encoded = quote(unquote(str(token)), safe="")
    if provider == "greenhouse":
        payload = _get_json(f"https://boards-api.greenhouse.io/v1/boards/{encoded}/jobs?content=true")
        postings = payload.get("jobs", [])
        return {str(job["id"]): job for job in postings if str(job.get("id")) in wanted}
    if provider == "ashby":
        payload = _get_json(f"https://api.ashbyhq.com/posting-api/job-board/{encoded}")
        postings = payload.get("jobs", [])
        return {str(job.get("id") or job.get("jobUrl")): job for job in postings
                if str(job.get("id") or job.get("jobUrl")) in wanted}
    if provider == "lever":
        postings = _get_json(f"https://api.lever.co/v0/postings/{encoded}?mode=json")
        return {str(job["id"]): job for job in postings if str(job.get("id")) in wanted}
    if provider == "smartrecruiters":
        if len(wanted) != 1:
            raise ValueError("SmartRecruiters detail fetch needs one posting ID")
        job_id = next(iter(wanted))
        url = f"https://api.smartrecruiters.com/v1/companies/{encoded}/postings/{quote(job_id, safe='')}"
        return {job_id: _get_json(url)}
    raise ValueError(f"Unsupported ATS provider: {provider}")


def _write_once(store: ObjectStore, key: str, data: bytes) -> None:
    if store.exists(key):
        if sha256(store.read_bytes(key)) != sha256(data):
            raise ValueError(f"Immutable artifact differs on retry: {key}")
    else:
        store.write_bytes(key, data)


def _cache_fresh(prior: dict | None, job: dict, now: datetime) -> bool:
    if not prior or prior.get("tracker_content_hash") != job["content_hash"]:
        return False
    if prior.get("source_url") != job["source"]["url"] or prior.get("provider") != job["source"]["ats"]:
        return False
    try:
        age = now - datetime.fromisoformat(prior["source_checked_at"].replace("Z", "+00:00"))
    except (KeyError, TypeError, ValueError):
        return False
    return 0 <= age.total_seconds() < MAX_CACHE_AGE_DAYS * 86400


def refresh_source_jds(
    store: ObjectStore,
    run_id: str,
    *,
    registry: dict[str, dict] | None = None,
    fetcher=None,
    now: datetime | None = None,
) -> dict:
    """Refresh target JDs; reuse recent unchanged official text from the last run."""
    summary_key = f"runs/{run_id}/source_enrichment.json"
    if store.exists(summary_key):
        return store.read_json(summary_key)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("Source check time must be timezone-aware")
    ingest = store.read_json(f"runs/{run_id}/ingest.json")
    jobs = read_jsonl(store.read_bytes(ingest["snapshot_key"]))
    screening = read_jsonl(store.read_bytes(f"runs/{run_id}/title_screening.jsonl"))
    targets = {row["job_id"] for row in screening if row["scope"] == "target"}
    if len(screening) != len(jobs) or len({row["job_id"] for row in screening}) != len(jobs):
        raise ValueError("Title screening does not cover the snapshot exactly")

    registry_key = f"runs/{run_id}/source_registry.json"
    if store.exists(registry_key):
        sources = store.read_json(registry_key)
    else:
        if registry is None:
            companies = _get_json(REGISTRY_URL)
            registry = {item["name"]: item["source"] for item in companies
                        if item.get("name") and isinstance(item.get("source"), dict)}
        sources = registry
        store.write_json(registry_key, sources)

    previous = {}
    if store.exists("prepared/current.json"):
        pointer = store.read_json("prepared/current.json")
        if pointer.get("source_checked_key"):
            previous = {row["job_id"]: row for row in
                        read_jsonl(store.read_bytes(pointer["source_checked_key"]))}

    checked: list[dict] = []
    unresolved: list[dict] = []
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    group_sources: dict[tuple[str, str], dict] = {}
    fetched_counts: Counter[str] = Counter()
    unresolved_counts: Counter[str] = Counter()
    reused_count = 0

    def fail(job: dict, reason: str, detail: str | None = None) -> None:
        unresolved.append({"job_id": job["job_id"], "company": job["company"],
                           "provider": job["source"]["ats"], "source_job_id": job["source"]["source_job_id"],
                           "official_url": job["source"]["url"], "reason": reason,
                           "detail": detail,
                           "tracker_content_hash": job["content_hash"]})
        unresolved_counts[reason] += 1

    for job in jobs:
        if job["job_id"] not in targets:
            continue
        prior = previous.get(job["job_id"])
        if _cache_fresh(prior, job, now):
            checked.append({**prior, "check_kind": "reused"})
            reused_count += 1
            continue
        provider = job["source"]["ats"]
        if provider not in SUPPORTED:
            fail(job, "unsupported_provider")
            continue
        source = sources.get(job["company"]) or {}
        if source.get("provider") != provider or not source.get("token"):
            fail(job, "missing_registry_source")
            continue
        if provider == "workday" and not posting_key(job):
            fail(job, "missing_listing_path")
            continue
        groups[(provider, str(source["token"]))].append(job)
        group_sources[(provider, str(source["token"]))] = source

    fetcher = fetcher or fetch_board
    tasks = {}
    with ThreadPoolExecutor(max_workers=MAX_WORKERS) as pool:
        for (provider, token), group in groups.items():
            if provider == "workday":
                source = group_sources[(provider, token)]
                for job in group:
                    tasks[pool.submit(fetcher, provider, token, {posting_key(job)}, source=source)] = (provider, [job])
            elif provider in PER_POSTING:
                for job in group:
                    tasks[pool.submit(fetcher, provider, token, {posting_key(job)})] = (provider, [job])
            else:
                wanted = {posting_key(job) for job in group}
                tasks[pool.submit(fetcher, provider, token, wanted)] = (provider, group)
        for future in as_completed(tasks):
            provider, group = tasks[future]
            try:
                postings = future.result()
            except Exception as error:
                for job in group:
                    fail(job, "source_request_failed", f"{type(error).__name__}: {str(error)[:180]}")
                continue
            for job in group:
                posting = postings.get(posting_key(job))
                if posting is None:
                    fail(job, "posting_not_current")
                    continue
                text, fields = source_text(provider, posting)
                if len(re.sub(r"\s+", " ", text).strip()) < MIN_CHARS or len(text.split()) < MIN_WORDS:
                    fail(job, "source_jd_missing_or_short")
                    continue
                checked.append({"job_id": job["job_id"], "provider": provider,
                                "source_job_id": job["source"]["source_job_id"],
                                "source_url": job["source"]["url"],
                                "tracker_content_hash": job["content_hash"],
                                "description_text": text, "content_hash": "sha256:" + sha256(text),
                                "source_fields": fields, "source_checked_at": now.isoformat(),
                                "check_kind": "fetched", "verification": "source_api_fields_collected"})
                fetched_counts[provider] += 1

    checked.sort(key=lambda row: row["job_id"])
    unresolved.sort(key=lambda row: row["job_id"])
    if len(checked) + len(unresolved) != len(targets):
        raise ValueError("Source check does not account for every target job")
    checked_key = f"runs/{run_id}/source_checked_jds.jsonl"
    unresolved_key = f"runs/{run_id}/source_unresolved.jsonl"
    checked_data, unresolved_data = jsonl(checked), jsonl(unresolved)
    _write_once(store, checked_key, checked_data)
    _write_once(store, unresolved_key, unresolved_data)
    summary = {"run_id": run_id, "tracker_run_id": ingest["tracker_run_id"],
               "target_count": len(targets), "source_checked_count": len(checked),
               "source_fetched_count": sum(fetched_counts.values()), "source_reused_count": reused_count,
               "unresolved_count": len(unresolved), "fetched_by_provider": dict(fetched_counts),
               "unresolved_by_reason": dict(unresolved_counts), "source_checked_key": checked_key,
               "source_unresolved_key": unresolved_key, "registry_key": registry_key,
               "artifact_sha256": {"source_checked": sha256(checked_data),
                                   "source_unresolved": sha256(unresolved_data)}}
    store.write_json(summary_key, summary)
    return summary
