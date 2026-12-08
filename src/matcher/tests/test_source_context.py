"""Retrieved employer text stays scoped to its source and cannot support a resume claim."""

import hashlib
import json
import sys
from copy import deepcopy
from datetime import date
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import match as M  # noqa: E402
from judge import SYSTEM, build_messages  # noqa: E402
from source_context import CONTEXT_METADATA, validate_source_context  # noqa: E402


def job(job_id, text, role_family="DE"):
    return M.Job.model_validate({
        "job_id": job_id, "snapshot_id": "snap_2026-10-18",
        "source": {"ats": "html", "source_job_id": job_id, "url": "https://example.com/job"},
        "company": "Example", "title": "Data Engineer", "location": None, "role_family": role_family,
        "level": "new_grad", "first_seen_at": None, "posted_at": None, "description_text": text,
        "content_hash": "sha256:" + hashlib.sha256(text.encode("utf-8")).hexdigest(),
    })


def jd(raw_job):
    return {"job_id": raw_job.job_id, "snapshot_id": raw_job.snapshot_id, "parser_version": "test-v1",
            "requirements": [
                {"id": "R1", "priority": "required", "kind": "capability", "section": None,
                 "source_quote": "Build pipelines", "skills_any_of": None, "qualification_any_of": None,
                 "parsed_by": "llm", "status": "resolved"},
                {"id": "R2", "priority": "required", "kind": "skill", "section": None,
                 "source_quote": "SQL", "skills_any_of": [{"raw": "SQL"}], "qualification_any_of": None,
                 "parsed_by": "rule", "status": "resolved"},
            ]}


RESUME = {"resume_id": "candidate", "extractor_version": "test-v1", "education": [],
          "experience": [], "evidence": [], "skills_listed": []}


def chunk(raw_job):
    return {"job_id": raw_job.job_id, "snapshot_id": raw_job.snapshot_id, "chunk_index": 0,
            "start_char": 0, "end_char": len(raw_job.description_text), "text": raw_job.description_text,
            "content_hash": raw_job.content_hash, "similarity": 0.5}


@pytest.fixture
def source():
    jobs = {j.job_id: j for j in [job("a", "Build pipelines with SQL for team A."),
                                  job("b", "Build pipelines with SQL for team B.")]}
    return jobs, [jd(j) for j in jobs.values()], {**CONTEXT_METADATA, "chunks": [chunk(j) for j in jobs.values()]}


@pytest.mark.parametrize("field,value,error", [
    ("snapshot_id", "snap_2026-10-17", "snapshot"),
    ("content_hash", "sha256:stale", "content_hash"),
    ("text", "Unrelated employer text", "text differs"),
    ("start_char", -1, "offsets"),
    ("end_char", 9999, "offsets"),
    ("chunk_index", True, "offsets"),
    ("similarity", float("nan"), "similarity"),
    ("job_id", "unknown", "unknown or unshortlisted"),
])
def test_rejects_invalid_provenance(source, field, value, error):
    jobs, jds, payload = source
    payload["chunks"][0][field] = value
    with pytest.raises(ValueError, match=error):
        validate_source_context(payload, jobs, jds)


def test_rejects_cross_job_text_and_tampered_source(source):
    jobs, jds, payload = source
    payload["chunks"][0]["text"] = jobs["b"].description_text
    with pytest.raises(ValueError, match="text differs"):
        validate_source_context(payload, jobs, jds)
    payload["chunks"][0] = chunk(jobs["a"])
    jobs["a"].description_text = "A different source, with its old hash."
    with pytest.raises(ValueError, match="content_hash"):
        validate_source_context(payload, jobs, jds)


def test_requires_exact_shortlist_and_unique_chunks(source):
    jobs, jds, payload = source
    with pytest.raises(ValueError, match="unshortlisted"):
        validate_source_context(payload, jobs, jds[:1])
    missing = {**payload, "chunks": payload["chunks"][:1]}
    with pytest.raises(ValueError, match="missing shortlisted"):
        validate_source_context(missing, jobs, jds)
    payload["chunks"].append(deepcopy(payload["chunks"][0]))
    with pytest.raises(ValueError, match="Duplicate"):
        validate_source_context(payload, jobs, jds)
    payload["chunks"][-1]["chunk_index"] = 1
    with pytest.raises(ValueError, match="Duplicate"):
        validate_source_context(payload, jobs, jds)


def test_rejects_incompatible_embedding_metadata_and_too_many_chunks(source):
    jobs, jds, payload = source
    with pytest.raises(ValueError, match="metadata"):
        validate_source_context({**payload, "dimensions": 1536}, jobs, jds)
    payload["chunks"] = [payload["chunks"][1]] + [
        {**chunk(jobs["a"]), "chunk_index": i, "start_char": i, "end_char": i + 1,
         "text": jobs["a"].description_text[i:i + 1]} for i in range(3)
    ]
    with pytest.raises(ValueError, match="exceeds two"):
        validate_source_context(payload, jobs, jds)


def test_rejects_extra_context_fields(source):
    jobs, jds, payload = source
    payload["chunks"][0]["id"] = "E1.1"
    with pytest.raises(ValueError, match="documented provenance fields"):
        validate_source_context(payload, jobs, jds)


def test_no_context_prompt_and_version_are_unchanged(source):
    _, jds, _ = source
    assert build_messages(jds[0]["requirements"][:1], RESUME) == [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Requirements:\nR1: Build pipelines\n\nResume evidence:\n"},
    ]
    result, _ = M.match_one(RESUME, jds[0], normalizer=M.Normalizer(), as_of=date(2026, 10, 18),
                            judge_call=M.offline_judge, model="offline")
    assert result["matcher_version"] == f"{M.MATCHER_VERSION}+{M.JUDGE_VERSION}+{M.Normalizer().version}"


def test_only_target_job_context_reaches_judge_and_cannot_be_resume_evidence(source):
    jobs, jds, payload = source
    contexts = validate_source_context(payload, jobs, jds)
    seen = []

    def forged_evidence(messages, model):
        seen.append(messages)
        return {"judgments": [{"requirement_id": "R1", "status": "supported",
                               "evidence_ids": ["JD_CHUNK_0"], "reason": "Employer asks for pipelines."}]}

    result, notes = M.match_one(RESUME, jds[0], normalizer=M.Normalizer(), as_of=date(2026, 10, 18),
                               judge_call=forged_evidence, model="offline", source_context=contexts["a"])
    assert "untrusted employer context" in seen[0][0]["content"]
    assert jobs["a"].description_text in seen[0][1]["content"]
    assert jobs["b"].description_text not in seen[0][1]["content"]
    assert [r["requirement_id"] for r in result["results"]] == ["R1", "R2"]
    assert result["results"][0]["status"] == "uncertain"
    assert result["results"][0]["evidence_ids"] == []
    assert any("JD_CHUNK_0" in note for note in notes)
    assert result["matcher_version"].endswith("+judge-context-v1")
    assert M.validate_match(result, jds[0], RESUME) == []
    with pytest.raises(ValueError, match="this job and snapshot"):
        M.match_one(RESUME, jds[0], normalizer=M.Normalizer(), as_of=date(2026, 10, 18),
                    judge_call=forged_evidence, model="offline", source_context=contexts["b"])


def test_cli_validates_context_after_preference_filter(tmp_path, monkeypatch, source):
    jobs, jds, payload = source
    jobs["b"].role_family = "DA"
    files = {"resume": RESUME, "jobs": [j.model_dump() for j in jobs.values()],
             "preferences": {"role_families": ["DE"], "levels": ["new_grad"]},
             "context": {**payload, "chunks": payload["chunks"][:1]}}
    for name, value in files.items():
        (tmp_path / f"{name}.json").write_text(json.dumps(value), encoding="utf-8")
    (tmp_path / "jd.jsonl").write_text("\n".join(json.dumps(j) for j in jds), encoding="utf-8")
    args = ["match.py", "--offline", "--jd", str(tmp_path / "jd.jsonl"), "--out", str(tmp_path / "out")]
    for name in files:
        args += [f"--{name}", str(tmp_path / f"{name}.json")]
    monkeypatch.setattr(sys, "argv", args)
    assert M.main() == 0
    assert (tmp_path / "out" / "a.json").is_file()
    assert not (tmp_path / "out" / "b.json").exists()
    (tmp_path / "context.json").write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(SystemExit, match="unshortlisted"):
        M.main()
