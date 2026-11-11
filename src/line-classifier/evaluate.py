"""Compare systems on the human-reviewed test set: the rule parser (baseline), the LLM labels, and trained models.

Gold labels: label_human in data/labels/lines/test_draft.csv (Claude-drafted, human-reviewed).
Positive class = "check this line against the resume".

Run from the repository root:
    uv run --project src/line-classifier python src/line-classifier/evaluate.py
    uv run --project src/line-classifier python src/line-classifier/evaluate.py --models out/line-classifier/*/predictions.jsonl

Outputs: out/line-classifier/eval/report.json and report.md (+ errors_<system>.csv for error analysis)
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import random
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LABELS = ROOT / "data/labels/lines"


def metrics(gold: dict, pred: dict) -> dict:
    ids = [i for i in gold if i in pred]
    tp = sum(1 for i in ids if gold[i] and pred[i])
    fp = sum(1 for i in ids if not gold[i] and pred[i])
    fn = sum(1 for i in ids if gold[i] and not pred[i])
    tn = sum(1 for i in ids if not gold[i] and not pred[i])
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return {"lines": len(ids), "coverage": round(len(ids) / len(gold), 4), "kept": tp + fp,
            "kept_but_not_requirement": fp, "missed_requirements": fn,
            "precision": round(p, 4), "recall": round(r, 4),
            "f1": round(2 * p * r / (p + r), 4) if p + r else 0.0,
            "accuracy": round((tp + tn) / len(ids), 4) if ids else 0.0}


def bootstrap(gold: dict, pred: dict, job_of: dict, base: dict | None = None, n: int = 1000, seed: int = 0) -> dict:
    """95% intervals by resampling whole jobs (lines of one posting are not independent)."""
    jobs = sorted({job_of[i] for i in gold})
    by_job = defaultdict(list)
    for i in gold:
        by_job[job_of[i]].append(i)
    rng = random.Random(seed)
    stats = defaultdict(list)
    for _ in range(n):
        ids = [i for j in (rng.choice(jobs) for _ in jobs) for i in by_job[j]]
        g = {k: gold[k] for k in ids}
        m = metrics(g, {k: pred[k] for k in ids if k in pred})
        for key in ("precision", "recall", "f1"):
            stats[key].append(m[key])
        if base is not None:
            stats["f1_minus_baseline"].append(m["f1"] - metrics(g, {k: base[k] for k in ids})["f1"])
    return {k: [round(float(sorted(v)[int(0.025 * n)]), 3), round(float(sorted(v)[int(0.975 * n)]), 3)]
            for k, v in stats.items()}


def average_precision(gold: dict, score: dict, job_of: dict, n: int = 1000, seed: int = 0) -> dict:
    """Threshold-free ranking quality (area under the precision-recall curve), with a 95% interval by job."""
    from sklearn.metrics import average_precision_score
    ids = [i for i in gold if i in score]
    point = average_precision_score([gold[i] for i in ids], [score[i] for i in ids])
    by_job = defaultdict(list)
    for i in ids:
        by_job[job_of[i]].append(i)
    jobs, rng, vals = sorted(by_job), random.Random(seed), []
    for _ in range(n):
        sample = [i for j in (rng.choice(jobs) for _ in jobs) for i in by_job[j]]
        vals.append(average_precision_score([gold[i] for i in sample], [score[i] for i in sample]))
    vals.sort()
    return {"ap": round(float(point), 4), "ap_ci95": [round(vals[int(0.025 * n)], 3), round(vals[int(0.975 * n)], 3)]}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--gold", type=Path, default=LABELS / "test_draft.csv")
    ap.add_argument("--models", nargs="*", default=[],
                    help="predictions.jsonl files or patterns (quoted globs work in PowerShell too), "
                         "e.g. 'out/line-classifier/*/predictions.jsonl'")
    ap.add_argument("--guide", default="line-guide-v2", help="LLM labels made with this guide")
    ap.add_argument("--out", type=Path, default=ROOT / "out/line-classifier/eval")
    args = ap.parse_args()

    with open(args.gold, encoding="utf-8-sig") as f:
        gold_rows = list(csv.DictReader(f))
    gold = {r["line_id"]: int(r["label_human"]) for r in gold_rows}
    meta = {r["line_id"]: r for r in gold_rows}
    changed = sum(1 for r in gold_rows if "label_draft" in r and r["label_draft"] != r["label_human"])

    lines = {}
    for x in (LABELS / "lines.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            lines[d["line_id"]] = d
    systems = {"rule parser (baseline)": {i: int(lines[i]["parser_kept"]) for i in gold}}

    llm_path = LABELS / "labels_llm.jsonl"
    if llm_path.exists():
        llm = {}
        for x in llm_path.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                if d.get("guide_version") == args.guide and d["line_id"] in gold and d.get("model") != "offline":
                    llm[d["line_id"]] = int(d["label_llm"])
        if llm:
            systems[f"LLM labels ({args.guide})"] = llm
        fix_path = LABELS / "labels_llm_fix.jsonl"
        if llm and fix_path.exists():   # same labels with the preferred-section relabels applied
            fixed = dict(llm)
            for x in fix_path.read_text(encoding="utf-8").splitlines():
                if x.strip():
                    d = json.loads(x)
                    if d.get("guide_version") == args.guide and d["line_id"] in gold and d.get("model") != "offline":
                        fixed[d["line_id"]] = int(d["label_llm"])
            if fixed != llm:
                systems[f"LLM labels ({args.guide}) + preferred fix"] = fixed

    model_scores = {}
    paths = sorted({Path(p) for pat in args.models for p in (glob.glob(pat) or [pat])})
    for path in paths:
        if not path.exists():
            print(f"skipping {path}: not found")
            continue
        preds, score_of, name = {}, {}, path.parent.name
        for x in path.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                if d["line_id"] in gold:
                    preds[d["line_id"]] = int(d["pred"])
                    if "score" in d:
                        score_of[d["line_id"]] = float(d["score"])
                    name = d.get("model", name)
        systems[f"model: {name}"] = preds
        if len(score_of) == len(gold):
            model_scores[f"model: {name}"] = score_of

    args.out.mkdir(parents=True, exist_ok=True)
    report = {"gold": str(args.gold), "gold_lines": len(gold), "gold_positive": sum(gold.values()),
              "gold_jobs": len({meta[i]['job_id'] for i in gold}), "lines_differing_from_first_draft": changed, "systems": {}}
    for name, pred in systems.items():
        m = metrics(gold, pred)
        # per job: noise lines that would reach the matcher
        per_job = defaultdict(int)
        for i in gold:
            if i in pred and pred[i] and not gold[i]:
                per_job[meta[i]["company"] + " | " + meta[i]["title"][:40]] += 1
        m["worst_jobs_by_noise"] = sorted(per_job.items(), key=lambda kv: -kv[1])[:5]
        if m["coverage"] == 1:
            base = None if name.startswith("rule parser") else systems["rule parser (baseline)"]
            m["ci95"] = bootstrap(gold, pred, {i: meta[i]["job_id"] for i in gold}, base)
        if name in model_scores:
            m.update(average_precision(gold, model_scores[name], {i: meta[i]["job_id"] for i in gold}))
        report["systems"][name] = m
        safe = "".join(ch if ch.isalnum() else "_" for ch in name)[:60]
        with open(args.out / f"errors_{safe}.csv", "w", newline="", encoding="utf-8-sig") as f:
            w = csv.writer(f)
            w.writerow(["error", "line_id", "company", "section_heading", "text"])
            for i in gold:
                if i in pred and pred[i] != gold[i]:
                    w.writerow(["kept_but_not_requirement" if pred[i] else "missed_requirement", i,
                                meta[i]["company"], meta[i]["section_heading"], meta[i]["text"]])

    (args.out / "report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    hdr = ("| System | Lines | Precision | Recall | F1 (95% CI by job) | F1 gain vs baseline (95% CI) | "
           "Kept but not a requirement | Missed requirements | Avg precision, threshold-free (95% CI) |")
    md = [f"# Line classifier evaluation", "",
          f"Gold: {len(gold)} lines from {report['gold_jobs']} test jobs, {report['gold_positive']} positive "
          f"(Claude-drafted, reviewed and corrected by a team member; {changed} lines differ from the first draft "
          f"after review and the lenient v2 rule).", "", hdr, "|---|---|---|---|---|---|---|---|---|"]
    for name, m in report["systems"].items():
        ci = m.get("ci95", {})
        f1ci = f" [{ci['f1'][0]:.3f}, {ci['f1'][1]:.3f}]" if "f1" in ci else ""
        gain = f"[{ci['f1_minus_baseline'][0]:+.3f}, {ci['f1_minus_baseline'][1]:+.3f}]" if "f1_minus_baseline" in ci else "-"
        md.append(f"| {name} | {m['lines']} | {m['precision']:.3f} | {m['recall']:.3f} | {m['f1']:.3f}{f1ci} | {gain} | "
                  f"{m['kept_but_not_requirement']} | {m['missed_requirements']} | "
                  + (f"{m['ap']:.3f} [{m['ap_ci95'][0]:.3f}, {m['ap_ci95'][1]:.3f}] |" if "ap" in m else "- |"))
    (args.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    for name, m in report["systems"].items():
        if m["coverage"] < 1:
            print(f"note: {name} covers {m['coverage']:.0%} of the test lines (labeling still running?)")
    print(f"\nWrote {args.out}/report.md, report.json and errors_*.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
