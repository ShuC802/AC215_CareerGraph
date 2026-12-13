"""Acceptance benchmark for v6 line selection on the 36 held-out JDs (integration spec, step 7.2).

Same computation as Pipeline_Test_v5 cell A, but through the repo's code: stored v5 classifier
scores -> three bands -> the middle band judged by gpt-oss-120b with ``select_v5.select`` and
the v5 guide -> compared line by line with the v5 labels.

Colab result this must reproduce (+-0.02): any label P 0.822, R 0.978, F1 0.893.
Pass: recall >= 0.96 and F1 >= 0.87.

    python scripts/benchmark_v6.py --project <gcp-project> \
        --lines lines_539_v2.jsonl.gz --labels labels3_v5.jsonl --scores predictions3_v5.jsonl

The three files are in Drive ``CareerGraph Practice/`` and ``CareerGraph Practice/retrain/``.
Needs Vertex access (``gcloud auth application-default login``) and gpt-oss enabled.
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src" / "jd-parser"), str(ROOT / "schemas")]
import select_v5  # noqa: E402
import v6_pipeline  # noqa: E402

RECALL_MIN, F1_MIN = 0.96, 0.87


def make_ask(project: str, model: str):
    import google.auth
    import google.auth.transport.requests
    import requests

    url = f"https://aiplatform.googleapis.com/v1/projects/{project}/locations/global/endpoints/openapi/chat/completions"
    creds, _ = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    lock, calls = threading.Lock(), {"n": 0}

    def ask(messages):
        error = ""
        for attempt in range(5):
            with lock:
                if not creds.valid:
                    creds.refresh(google.auth.transport.requests.Request())
                calls["n"] += 1
            try:
                r = requests.post(url, timeout=240, json={"model": model, "temperature": 0, "max_tokens": 16000,
                                                          "messages": messages},
                                  headers={"Authorization": f"Bearer {creds.token}", "x-goog-user-project": project})
                if r.status_code == 200:
                    text = r.json()["choices"][0]["message"].get("content") or ""
                    return json.loads(text[text.index("{"):text.rindex("}") + 1])
                error = f"HTTP {r.status_code}: {r.text[:200]}"
                if r.status_code != 429 and r.status_code < 500:
                    break
            except (requests.RequestException, ValueError) as exc:
                error = f"{type(exc).__name__}: {exc}"[:200]
            time.sleep(min(60, 5 * 2 ** attempt))
        raise RuntimeError(error)

    return ask, calls


def prf(pred: dict, true: dict) -> tuple[float, float, float]:
    tp = sum(1 for i in pred if pred[i] and true[i])
    p = tp / max(1, sum(1 for i in pred if pred[i]))
    r = tp / max(1, sum(1 for i in true if true[i]))
    return p, r, 2 * p * r / max(1e-9, p + r)


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    cli.add_argument("--project", required=True)
    cli.add_argument("--model", default="openai/gpt-oss-120b-maas")
    cli.add_argument("--lines", type=Path, required=True)
    cli.add_argument("--labels", type=Path, required=True)
    cli.add_argument("--scores", type=Path, required=True)
    cli.add_argument("--workers", type=int, default=8)
    cli.add_argument("--out", type=Path, default=Path("benchmark_v6.json"))
    args = cli.parse_args()

    rows = [json.loads(line) for line in gzip.open(args.lines, "rt", encoding="utf-8")]
    label = {}
    for line in args.labels.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            label.update(json.loads(line)["labels"])
    score = {}
    for line in args.scores.read_text(encoding="utf-8").split("\n"):
        if line.strip():
            d = json.loads(line)
            score[d["line_id"]] = d
    test = defaultdict(list)
    for r in rows:
        if r["split"] == "test":
            test[r["job_id"]].append(dict(r, n=r["line_no"]))

    ask, calls = make_ask(args.project, args.model)
    started = time.time()

    def run(job):
        lines = test[job]
        scores = np.array([[score[r["line_id"]][k] for k in select_v5.KINDS] for r in lines])
        picked, trace = select_v5.select(lines, scores, ask, v6_pipeline.GUIDE, lines[0]["title"], lines[0]["company"])
        return job, picked, trace

    final, bands = {}, {}
    with ThreadPoolExecutor(args.workers) as pool:
        for job, picked, trace in pool.map(run, list(test)):
            for r, t in zip(test[job], trace):
                final[r["line_id"]] = "".join(sorted(picked.get(r["n"], set())))
                bands[r["line_id"]] = t["band"]
    ids = list(final)
    report = {"jobs": len(test), "lines": len(ids), "mid_lines": sum(b == "mid" for b in bands.values()),
              "llm_calls": calls["n"], "seconds": round(time.time() - started), "metrics": {}}
    for name, k in (("any", None), ("G", "G"), ("S", "S"), ("I", "I")):
        pred = {i: bool(final[i]) if k is None else k in final[i] for i in ids}
        true = {i: bool(label[i]) if k is None else k in label[i] for i in ids}
        p, r, f = prf(pred, true)
        report["metrics"][name] = {"precision": round(p, 3), "recall": round(r, 3), "f1": round(f, 3),
                                   "kept": sum(pred.values()), "labelled": sum(true.values())}
    mid = [i for i in ids if bands[i] == "mid"]
    report["mid_agreement"] = round(sum(bool(final[i]) == bool(label[i]) for i in mid) / max(1, len(mid)), 3)
    any_ = report["metrics"]["any"]
    report["pass"] = any_["recall"] >= RECALL_MIN and any_["f1"] >= F1_MIN
    args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(("PASS" if report["pass"] else "FAIL") + f": recall {any_['recall']} (>= {RECALL_MIN}), F1 {any_['f1']} (>= {F1_MIN})")
    return 0 if report["pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
