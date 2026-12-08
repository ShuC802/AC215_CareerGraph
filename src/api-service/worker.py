"""Private Cloud Run worker invoked by Cloud Tasks for one resume request."""

from __future__ import annotations

from fastapi import FastAPI, HTTPException

from app import RUNS, RUN_STORE, process, re_full_run_id, write_json
from catalog import load_catalog_release

app = FastAPI(title="CareerGraph resume worker")


@app.post("/process/{run_id}")
def process_task(run_id: str) -> dict:
    if RUN_STORE is None:
        raise HTTPException(503, "Cloud run store is not configured")
    if not re_full_run_id(run_id):
        raise HTTPException(404, "Run not found")
    request_key = f"resume-runs/{run_id}/request.json"
    if not RUN_STORE.exists(request_key):
        raise HTTPException(404, "Run not found")
    status = RUN_STORE.read_json(f"resume-runs/{run_id}/status.json")
    if status["status"] == "complete":
        return {"run_id": run_id, "status": "complete", "reused": True}
    request = RUN_STORE.read_json(request_key)
    catalog = load_catalog_release(request["release_id"])
    folder = RUNS / run_id
    folder.mkdir(parents=True, exist_ok=True)
    input_name = request["input_name"]
    (folder / input_name).write_bytes(RUN_STORE.read_bytes(f"resume-runs/{run_id}/{input_name}"))
    preferences = RUN_STORE.read_json(f"resume-runs/{run_id}/preferences.json")
    write_json(folder / "preferences.json", preferences)
    write_json(folder / "release.json", {"release_id": catalog.release_id})
    process(folder, input_name, preferences, catalog)
    final = RUN_STORE.read_json(f"resume-runs/{run_id}/status.json")
    if final["status"] != "complete":
        raise HTTPException(500, final.get("message", "Resume processing failed"))
    return {"run_id": run_id, "status": "complete", "release_id": catalog.release_id}
