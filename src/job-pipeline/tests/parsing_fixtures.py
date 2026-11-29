"""Test-only adapters/workers. Reject every non-fixture job; not a step-D implementation."""
import time

ADAPTER_VERSION = "fixture-adapter-v1"


def convert(parsed):
    assert parsed.job_id.startswith("fixture-"), "This adapter is for tests only"
    quote = parsed.candidate_requirements[0].source_quote if parsed.candidate_requirements else None
    return {"job_id": parsed.job_id, "snapshot_id": parsed.snapshot_id,
            "parser_version": parsed.parser_version + "/" + ADAPTER_VERSION,
            "requirements": [{"id": "R1", "priority": "preferred", "kind": "capability", "section": None,
                "source_quote": quote, "skills_any_of": None, "qualification_any_of": None,
                "parsed_by": "rule", "status": "resolved"}] if quote else []}


def reject(parsed):
    raise ValueError("fixture adapter rejected output")


def reject_second(parsed):
    if parsed.job_id.endswith("two"):
        return reject(parsed)
    return convert(parsed)


def wrong_quote(parsed):
    value = convert(parsed)
    value["requirements"][0]["source_quote"] = "invented evidence"
    return value


def hang(root, job, settings, identity, models, prefix, pipe):
    from careergraph_jobs.parse_worker import Attempt
    from careergraph_jobs.parse_storage import ParseStore
    attempt = Attempt(ParseStore(root), prefix)
    attempt.event("fixture_hang")
    time.sleep(5)
    attempt.save("should_never_exist", {})


def crash(root, job, settings, identity, models, prefix, pipe):
    import os
    os._exit(17)
