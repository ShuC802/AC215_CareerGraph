"""Fault injection confined to spawned test workers."""
import time

def reject(root, job, settings, identity, models, prefix, pipe):
    from careergraph_jobs import parse_worker

    def fail(*args, **kwargs):
        raise ValueError("fixture parser failed")

    parse_worker.parse_selected = fail
    parse_worker.worker_entry(root, job, settings, identity, models, prefix, pipe)


def reject_second(root, job, settings, identity, models, prefix, pipe):
    from careergraph_jobs.parse_worker import worker_entry
    (reject if job["job_id"].endswith("two") else worker_entry)(
        root, job, settings, identity, models, prefix, pipe)


def wrong_quote(root, job, settings, identity, models, prefix, pipe):
    from careergraph_jobs import parse_worker
    original = parse_worker.parse_selected

    def corrupt(*args, **kwargs):
        value = original(*args, **kwargs)
        value.candidate_requirements[0].source_quote = "invented evidence"
        return value

    parse_worker.parse_selected = corrupt
    parse_worker.worker_entry(root, job, settings, identity, models, prefix, pipe)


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
