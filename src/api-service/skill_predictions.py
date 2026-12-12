"""Experimental route: given some skills, rank the skills that most often appear with them."""

from __future__ import annotations

import functools
import json
import sys
import threading
import traceback
from pathlib import Path
from typing import Annotated

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from catalog import Catalog, load_catalog_release

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src" / "skill-factor"))
from skill_factor.data import build_dataset, compile_skill_patterns, mentioned_skills  # noqa: E402
from skill_factor.evaluate import tune_and_fit_all  # noqa: E402
from skill_factor.gate import gate  # noqa: E402
from skill_factor.models import SkillPredictorBundle  # noqa: E402

router = APIRouter(prefix="/experimental/skill-predictions", tags=["experimental"])


class SkillRequest(BaseModel):
    skills: list[Annotated[str, StringConstraints(min_length=1, max_length=100)]] = Field(min_length=1, max_length=50)
    top_k: int = Field(default=5, ge=1, le=50)


def one_at_a_time(cached):
    """On Kubernetes a pod runs two requests at once. When both need a new catalog's model, the
    second waits for the first result; without this, both would do the same work on one CPU."""
    lock = threading.Lock()

    @functools.wraps(cached)
    def call(*args):
        with lock:
            return cached(*args)
    call.cache_info, call.cache_clear = cached.cache_info, cached.cache_clear
    return call


@one_at_a_time
@functools.lru_cache(maxsize=2)
def validation(jobs_path: Path | None = None, jds_path: Path | None = None) -> dict:
    """The validation gate's report for one job catalog (skill_factor/gate.py): cross-validated on
    that catalog's postings, passed only if the model beats the frequency baseline. Run once per
    catalog (about 3 seconds of CPU for 232 postings). A crash counts as a fail."""
    try:
        return gate(REPO, jobs_path=jobs_path, jds_path=jds_path)
    except Exception as exc:  # e.g. too few postings to make five employer-grouped folds
        traceback.print_exc()
        return {"passed": False, "error": str(exc)[:200]}


@one_at_a_time
@functools.lru_cache(maxsize=2)
def predictor(jobs_path: Path | None = None, jds_path: Path | None = None) -> tuple[SkillPredictorBundle, dict] | None:
    """Fit the co-occurrence model once per job catalog, at its first request, from that catalog's
    postings (default: the repository baseline). None when the model did not pass its validation
    gate on these postings, or the catalog is too small to fit: then nothing is served.

    A release's files never change (fixed release ID, checked SHA-256), so a fit, or a failed fit,
    stays valid; the cache keeps two catalogs, so a new daily release replaces the oldest."""
    # ponytail: fitted in memory (under 1 second for 232 postings), so there is no stored
    # model file to keep in step with the data. Store a fitted model when the fit gets slow.
    check = validation(jobs_path, jds_path)
    if not check["passed"]:
        return None
    try:
        # absent_known=False: tuned for the case served below (only listed skills are given), as the gate scored it
        dataset = build_dataset(REPO, jobs_path=jobs_path, jds_path=jds_path, absent_known=False)
        if dataset.source_sha256 != check["source_sha256"]:
            raise RuntimeError("the fitted files are not the files the gate checked")
        models, _ = tune_and_fit_all(dataset)
    except Exception:  # e.g. too few postings for any skill to pass the vocabulary threshold
        traceback.print_exc()
        return None  # cached too, so a small release is not fitted again for every card and poll
    bundle = SkillPredictorBundle("fitted-at-first-request", "cooccurrence", dataset.vocabulary, models,
                                  provenance=dataset.source_sha256)
    aliases = json.loads((REPO / "data" / "aliases.json").read_text(encoding="utf-8"))
    return bundle, compile_skill_patterns(aliases)


def files(catalog: Catalog | None) -> tuple[Path | None, Path | None]:
    """The postings to fit and check: a catalog's files, or (None, None) for the repository baseline."""
    return (catalog.jobs, catalog.jds) if catalog else (None, None)


def related_skills(jd: dict, catalog: Catalog | None = None, top_k: int = 3) -> dict | None:
    """For one parsed posting: the known skills it lists, and the skills that often appear with them
    in the postings of its job catalog (no catalog: the repository baseline)."""
    fitted = predictor(*files(catalog))
    if fitted is None:
        return None
    bundle, patterns = fitted
    mentioned = mentioned_skills(jd, patterns)  # the function that found skills in the training postings
    listed = [skill for skill in bundle.vocabulary if skill in mentioned]
    if not listed:
        return None
    return {"listed": listed, "often_also": bundle.predict(listed, [], top_k=top_k)["top_predictions"]}


def current_catalog() -> Catalog:
    try:
        return load_catalog_release()
    except Exception as exc:  # e.g. no access to the configured store
        raise HTTPException(503, f"Job catalog is unavailable: {str(exc)[:200]}") from exc


def current_predictor() -> tuple[SkillPredictorBundle, dict]:
    """The model for the job catalog that new requests use."""
    fitted = predictor(*files(current_catalog()))
    if fitted is None:
        raise HTTPException(503, "The model for this job catalog did not pass its validation gate, "
                                 "or the catalog is too small to fit. GET this address for the report.")
    return fitted


def model_summary(catalog: Catalog | None = None) -> dict | None:
    """For the matches page: the scores of the model behind the "Related skills" lines.
    None when no model is served."""
    check = validation(*files(catalog))
    if not check["passed"] or predictor(*files(catalog)) is None:
        return None
    return {"postings": check["postings"], "recall_at_3": check["metrics"]["cooccurrence"]["recall_at_3"],
            "baseline_recall_at_3": check["metrics"]["frequency"]["recall_at_3"]}


@router.get("")
def vocabulary() -> dict:
    """Whether a model is served for the current job catalog, its validation report (also when
    it failed), the skills it knows, and the hashes of the files it was fitted on."""
    paths = files(current_catalog())
    fitted = predictor(*paths)
    return {"experimental": True, "served": fitted is not None, "validation": validation(*paths),
            "skills": fitted[0].vocabulary if fitted else [],
            "fitted_on_sha256": fitted[0].provenance if fitted else {}}


@router.post("")
def predict(request: SkillRequest) -> dict:
    bundle, patterns = current_predictor()
    # The alias patterns that found skills in the postings also find them in the request,
    # so "Python" and "python3" both mean the skill "python".
    known: list[str] = []
    ignored: list[str] = []
    for name in request.skills:
        hits = [skill for skill in bundle.vocabulary if patterns[skill].search(name)]
        if hits:
            known.extend(skill for skill in hits if skill not in known)
        else:
            ignored.append(name)
    if not known:
        raise HTTPException(422, "None of these skills is in the model. GET this address for the list.")
    # Skills that are not in the request stay unknown; they are never treated as absent.
    result = bundle.predict(known, [], top_k=request.top_k)
    return {"experimental": True, "method": result["method"], "skills": known, "ignored": ignored,
            "predictions": result["top_predictions"]}
