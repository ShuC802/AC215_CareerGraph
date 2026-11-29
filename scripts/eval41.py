"""Parse eval on the 36 human-reviewed test JDs + 5 hand-labeled JDs only."""
import argparse
from collections import Counter
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("parse_regression", ROOT / "scripts/parse_regression.py")
pr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pr)

_full_meta = pr.label_meta


def subset_ids():
    return set(pr.human_lines()) | set(pr.hand_labeled())


def subset_meta():
    keep = subset_ids()
    return {k: v for k, v in _full_meta().items() if k in keep}


pr.label_meta = subset_meta  # build() and report() only see the 41 labeled JDs


def trace_key(store, status):
    key = status.get("attempt_key", "") + "/selection.json"
    if store.exists(key):
        return key
    prov = status.get("attempt_key", "") + "/provenance.json"
    if store.exists(prov):
        return store.read_json(prov).get("selection_key")
    return None


def rescued(store, run_id, statuses_key):
    labels = {r["job_id"]: r["label_job_id"]
              for r in pr.read_jsonl(store.read_bytes(f"runs/{run_id}/regression_labels.jsonl"))}
    gold = pr.human_lines()
    rows, counts = [], Counter()
    for st in store.read_json(statuses_key):
        if st["status"] not in {"parsed", "reused"} or "result_key" not in st:
            continue
        key = trace_key(store, st)
        if not key or not store.exists(key):
            continue
        job = labels[st["job_id"]]
        reqs = store.read_json(st["result_key"]).get("requirements", [])
        for line in store.read_json(key)["lines"]:
            if line.get("cell") != "rescued":
                continue
            g = gold.get(job, {}).get(line["line_no"])
            label = "unlabeled" if g is None else ("gold" if g[0] else "noise")
            made = [{"priority": r["priority"], "kind": r["kind"], "status": r["status"],
                     "quote": r["source_quote"][:200]}
                    for r in reqs if pr._overlap(r["source_quote"], line["text"])]
            outcome = ("gate" if any(m["priority"] in {"required", "eligibility"} for m in made)
                       else "preferred_only" if made else "nothing")
            counts[f"{label}:{outcome}"] += 1
            rows.append({"job_id": job, "line_no": line["line_no"], "reason": line.get("router_reason"),
                         "score": line.get("score"), "label": label, "outcome": outcome,
                         "text": line["text"][:200], "requirements": made})
    return {"counts": dict(sorted(counts.items())), "lines": rows}


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("command", choices=["build", "report"])
    cli.add_argument("--store", required=True)
    cli.add_argument("--run-id", required=True)
    cli.add_argument("--statuses-key")
    cli.add_argument("--output")
    a = cli.parse_args()
    store = pr.ObjectStore(a.store)
    if a.command == "build":
        missing = sorted(subset_ids() - set(_full_meta()))
        print(json.dumps({"build": pr.build(store, a.run_id), "missing_ids": missing}))
        return
    key = a.statuses_key
    prefix = a.store.rstrip("/") + "/"
    if key.startswith(prefix):
        key = key[len(prefix):]
    out = {"report": pr.report(store, a.run_id, key), "rescued": rescued(store, a.run_id, key)}
    path = Path(a.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(out, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"written": str(path), "status": out["report"]["status"],
                      "rescued_counts": out["rescued"]["counts"]}))


if __name__ == "__main__":
    main()
