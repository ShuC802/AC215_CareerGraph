"""Deterministic dataset preparation, employer-grouped splits, and evaluation masks."""

from __future__ import annotations

import hashlib
import json
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

# Exclude short ambiguous acronyms and common English words that collide in raw JD quotes
# (consistent with analysis/chow-liu-check protocol).
AMBIGUOUS_ALIASES = frozenset({"py", "tf", "dl", "ml", "js"})
EXCLUDED_CANONICAL_SKILLS = frozenset({
    "go",
    "r",
    "requests",
    "mice",
    "ray",
    "lambda",
    "statistics",
    "machine learning",
})

OBSERVED_PRESENT = 1
OBSERVED_ABSENT = 0
UNKNOWN_ENTRY = -1


@dataclass(frozen=True)
class MaskedEvalInstance:
    instance_id: str
    job_id: str
    company: str
    mask_index: int
    observed: np.ndarray  # shape (D,), values in {-1, 0, 1}
    ground_truth: np.ndarray  # shape (D,), binary {0, 1}


@dataclass(frozen=True)
class PreparedDataset:
    seed: int
    smoke: bool
    source_sha256: dict[str, str]
    vocabulary: list[str]
    train_job_ids: list[str]
    train_companies: list[str]
    train_matrix: np.ndarray  # shape (N_train, D), binary {0, 1}
    val_job_ids: list[str]
    val_companies: list[str]
    val_matrix: np.ndarray
    val_instances: list[MaskedEvalInstance]
    test_job_ids: list[str]
    test_companies: list[str]
    test_matrix: np.ndarray
    test_instances: list[MaskedEvalInstance]
    mask_fraction: float
    n_masks_per_job: int
    min_train_mentions: int
    total_raw_jobs: int
    deduplicated_jobs: int
    employer_count: int
    absent_known: bool = True   # False: the validation cases are the ones the app serves (make_masked_instances)


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def compile_skill_patterns(aliases_data: dict[str, Any]) -> dict[str, re.Pattern[str]]:
    patterns: dict[str, re.Pattern[str]] = {}
    for canonical, alias_list in sorted(aliases_data["skills"].items()):
        if canonical in EXCLUDED_CANONICAL_SKILLS:
            continue
        terms = [canonical] + [a for a in alias_list if a.strip().lower() not in AMBIGUOUS_ALIASES]
        regexes = [
            r"(?<![a-z0-9])" + re.escape(term.strip().lower()) + r"(?![a-z0-9])"
            for term in terms
            if term.strip()
        ]
        patterns[canonical] = re.compile("|".join(regexes), re.IGNORECASE)
    return patterns


def mentioned_skills(jd: dict[str, Any], patterns: dict[str, re.Pattern[str]]) -> set[str]:
    """Skills whose alias patterns match the source quotes of one posting's requirements."""
    quote_text = "\n".join(req.get("source_quote", "") for req in jd.get("requirements", []))
    return {skill for skill, pat in patterns.items() if pat.search(quote_text)}


def load_deduplicated_records(
    repo_root: Path,
    *,
    smoke: bool = False,
    seed: int = 7810,
    jobs_path: Path | None = None,
    jds_path: Path | None = None,
) -> tuple[list[dict[str, Any]], dict[str, re.Pattern[str]], dict[str, str]]:
    """jobs_path and jds_path default to the repository baseline; a job release passes its own files."""
    jobs_path = jobs_path or repo_root / "data" / "jobs" / "job.json"
    jds_path = jds_path or repo_root / "data" / "processed" / "jd_requirements.jsonl"
    aliases_path = repo_root / "data" / "aliases.json"

    # Each file is named by its path inside the repository (the full path for a file outside it).
    source_hashes = {
        (path.relative_to(repo_root).as_posix() if path.is_relative_to(repo_root) else str(path)): sha256_file(path)
        for path in (jobs_path, jds_path, aliases_path)
    }

    raw_jobs = json.loads(jobs_path.read_text(encoding="utf-8"))
    jds_by_id: dict[str, dict[str, Any]] = {}
    for line in jds_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            row = json.loads(line)
            jds_by_id[row["job_id"]] = row

    aliases_data = json.loads(aliases_path.read_text(encoding="utf-8"))
    patterns = compile_skill_patterns(aliases_data)

    # Exact content_hash deduplication, deterministic by sorted job_id
    seen_hashes: set[str] = set()
    deduped: list[dict[str, Any]] = []
    for job in sorted(raw_jobs, key=lambda item: item["job_id"]):
        content_hash = job["content_hash"]
        if content_hash in seen_hashes:
            continue
        seen_hashes.add(content_hash)
        mentions = mentioned_skills(jds_by_id[job["job_id"]], patterns)
        deduped.append({
            "job_id": job["job_id"],
            "company": job["company"],
            "content_hash": content_hash,
            "role_family": job.get("role_family", ""),
            "level": job.get("level", ""),
            "mentions": mentions,
            "_total_raw_jobs": len(raw_jobs),
        })

    if smoke:
        # Select a small employer-grouped subset (~42 jobs across ~24 employers) for fast smoke checks
        by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in deduped:
            by_company[rec["company"]].append(rec)
        rng = np.random.default_rng(seed)
        companies = sorted(by_company.keys())
        rng.shuffle(companies)
        chosen: list[dict[str, Any]] = []
        for comp in companies:
            chosen.extend(by_company[comp])
            if len(chosen) >= 42:
                break
        deduped = sorted(chosen, key=lambda item: item["job_id"])

    return deduped, patterns, source_hashes


def split_employers_three_way(
    records: list[dict[str, Any]],
    seed: int = 7810,
    fractions: tuple[float, float, float] = (0.70, 0.15, 0.15),
) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Assign entire employers to train/val/test balanced toward target job fractions."""
    by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_company[rec["company"]].append(rec)

    rng = np.random.default_rng(seed)
    companies = sorted(by_company.keys())
    rng.shuffle(companies)
    # Sort descending by employer posting count (ties broken by shuffled order)
    ordered = sorted(range(len(companies)), key=lambda idx: (-len(by_company[companies[idx]]), idx))

    total = len(records)
    targets = [max(1.0, frac * total) for frac in fractions]
    buckets: list[list[dict[str, Any]]] = [[], [], []]
    counts = [0, 0, 0]

    for idx in ordered:
        comp = companies[idx]
        group = by_company[comp]
        # Place into bucket furthest below its target ratio (a part with fraction 0 stays empty)
        best_bucket = min((b for b in range(3) if fractions[b] > 0), key=lambda b: (counts[b] / targets[b], b))
        buckets[best_bucket].extend(group)
        counts[best_bucket] += len(group)

    return (
        sorted(buckets[0], key=lambda r: r["job_id"]),
        sorted(buckets[1], key=lambda r: r["job_id"]),
        sorted(buckets[2], key=lambda r: r["job_id"]),
    )


def split_employers_kfold(
    records: list[dict[str, Any]],
    n_folds: int = 5,
    seed: int = 7810,
) -> list[list[dict[str, Any]]]:
    """Balanced employer-grouped K-fold partition."""
    by_company: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in records:
        by_company[rec["company"]].append(rec)

    rng = np.random.default_rng(seed)
    companies = sorted(by_company.keys())
    rng.shuffle(companies)
    ordered = sorted(range(len(companies)), key=lambda idx: (-len(by_company[companies[idx]]), idx))

    folds: list[list[dict[str, Any]]] = [[] for _ in range(n_folds)]
    counts = [0] * n_folds
    for idx in ordered:
        comp = companies[idx]
        group = by_company[comp]
        target_fold = min(range(n_folds), key=lambda f: (counts[f], f))
        folds[target_fold].extend(group)
        counts[target_fold] += len(group)

    return [sorted(fold, key=lambda r: r["job_id"]) for fold in folds]


def select_vocabulary_from_train(
    train_records: list[dict[str, Any]],
    candidate_skills: list[str],
    min_mentions: int = 7,
) -> list[str]:
    """Select canonical skills using ONLY training records to prevent split leakage."""
    n_train = len(train_records)
    counts: dict[str, int] = {}
    for skill in candidate_skills:
        c = sum(1 for rec in train_records if skill in rec["mentions"])
        if min_mentions <= c <= (n_train - min_mentions):
            counts[skill] = c
    return [skill for skill, _ in sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))]


def records_to_matrix(records: list[dict[str, Any]], vocabulary: list[str]) -> np.ndarray:
    mat = np.zeros((len(records), len(vocabulary)), dtype=np.int8)
    for i, rec in enumerate(records):
        mentions = rec["mentions"]
        for j, skill in enumerate(vocabulary):
            if skill in mentions:
                mat[i, j] = OBSERVED_PRESENT
    return mat


def make_masked_instances(
    matrix: np.ndarray,
    job_ids: list[str],
    companies: list[str],
    *,
    mask_fraction: float = 0.5,
    n_masks_per_job: int = 3,
    seed: int = 7810,
    absent_known: bool = True,
) -> list[MaskedEvalInstance]:
    """Create reproducible masked unseen-posting instances preserving {1, 0, -1} states.

    absent_known=False gives the case the app serves: the model is told only the skills a posting
    lists. A skill that is not hidden and not listed is unknown too, never "absent", and a case
    with no listed skill left is dropped, because the app shows no prediction for it."""
    n_jobs, n_skills = matrix.shape
    if n_skills < 2:
        raise ValueError("Vocabulary must contain at least 2 skills for masked evaluation")
    n_mask = min(n_skills - 1, max(1, int(round(mask_fraction * n_skills))))

    instances: list[MaskedEvalInstance] = []
    for row_idx in range(n_jobs):
        job_id = job_ids[row_idx]
        company = companies[row_idx]
        truth = matrix[row_idx].astype(np.int8, copy=True)
        for mask_idx in range(n_masks_per_job):
            digest = hashlib.sha256(f"{seed}:{job_id}:{mask_idx}".encode("utf-8")).digest()
            local_seed = int.from_bytes(digest[:8], "little")
            rng = np.random.default_rng(local_seed)
            masked_cols = rng.choice(n_skills, size=n_mask, replace=False)
            observed = truth.copy()
            observed[masked_cols] = UNKNOWN_ENTRY
            if not absent_known:
                observed[observed == OBSERVED_ABSENT] = UNKNOWN_ENTRY
                if not np.any(observed == OBSERVED_PRESENT):
                    continue
            instances.append(
                MaskedEvalInstance(
                    instance_id=f"{job_id}#m{mask_idx}",
                    job_id=job_id,
                    company=company,
                    mask_index=mask_idx,
                    observed=observed,
                    ground_truth=truth,
                )
            )
    return instances


def build_dataset(
    repo_root: Path,
    *,
    seed: int = 7810,
    smoke: bool = False,
    min_train_mentions: int | None = None,
    mask_fraction: float = 0.5,
    n_masks_per_job: int | None = None,
    jobs_path: Path | None = None,
    jds_path: Path | None = None,
    absent_known: bool = True,
) -> PreparedDataset:
    records, patterns, source_hashes = load_deduplicated_records(repo_root, smoke=smoke, seed=seed,
                                                                 jobs_path=jobs_path, jds_path=jds_path)
    total_raw = records[0]["_total_raw_jobs"] if records else 0
    employers = len({r["company"] for r in records})

    train_recs, val_recs, test_recs = split_employers_three_way(records, seed=seed)
    eff_min_mentions = min_train_mentions if min_train_mentions is not None else (2 if smoke else 7)
    eff_masks = n_masks_per_job if n_masks_per_job is not None else (1 if smoke else 3)

    vocab = select_vocabulary_from_train(
        train_recs,
        sorted(patterns.keys()),
        min_mentions=eff_min_mentions,
    )
    if len(vocab) < 4:
        raise RuntimeError(f"Selected vocabulary too small ({len(vocab)}); lower min_train_mentions")

    train_mat = records_to_matrix(train_recs, vocab)
    val_mat = records_to_matrix(val_recs, vocab)
    test_mat = records_to_matrix(test_recs, vocab)

    val_ids = [r["job_id"] for r in val_recs]
    val_comps = [r["company"] for r in val_recs]
    test_ids = [r["job_id"] for r in test_recs]
    test_comps = [r["company"] for r in test_recs]

    val_instances = make_masked_instances(
        val_mat, val_ids, val_comps,
        mask_fraction=mask_fraction, n_masks_per_job=eff_masks, seed=seed + 101, absent_known=absent_known,
    )
    test_instances = make_masked_instances(
        test_mat, test_ids, test_comps,
        mask_fraction=mask_fraction, n_masks_per_job=eff_masks, seed=seed + 202, absent_known=absent_known,
    )

    return PreparedDataset(
        seed=seed,
        smoke=smoke,
        source_sha256=source_hashes,
        vocabulary=vocab,
        train_job_ids=[r["job_id"] for r in train_recs],
        train_companies=[r["company"] for r in train_recs],
        train_matrix=train_mat,
        val_job_ids=val_ids,
        val_companies=val_comps,
        val_matrix=val_mat,
        val_instances=val_instances,
        test_job_ids=test_ids,
        test_companies=test_comps,
        test_matrix=test_mat,
        test_instances=test_instances,
        mask_fraction=mask_fraction,
        n_masks_per_job=eff_masks,
        min_train_mentions=eff_min_mentions,
        total_raw_jobs=total_raw,
        deduplicated_jobs=len(records),
        employer_count=employers,
        absent_known=absent_known,
    )
