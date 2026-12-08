"""Re-ask the LLM about lines under "preferred / bonus / nice to have" headings, with an explicit reminder.

Why: the guide says a concrete skill is 1 even when it is only preferred, but with prompt v4 the LLM often
labeled whole bonus sections 0 (20 of 87 extra jobs had every bonus line at 0, against 1 of 55 snapshot
train jobs). The trained model then learned "h:points for" and "preferred experience" as drop signals.

What it does:
  * finds every job (all splits, snapshot and extra) with lines under a preferred-type heading
  * asks the same model again, same system prompt, plus one reminder naming that section
  * keeps the new label ONLY for lines under those headings; all other lines keep their v4 label
  * writes the new labels as overrides to labels_llm_fix.jsonl (labels_llm.jsonl is not touched, so
    label_llm.py reruns cannot undo the fix and the fix can be switched off: train.py --no-fix)
  * test jobs are relabeled too, only so evaluate.py can compare v4 and fixed LLM labels against the human
    gold; test labels are never used for training

Run from the repository root (same environment as label_llm.py):
    uv run --project src/matcher python src/line-classifier/relabel_preferred.py --model openai/gpt-oss-120b-maas
    uv run --project src/matcher python src/line-classifier/relabel_preferred.py --dry-run   # only list jobs

Outputs (data/labels/lines/): labels_llm_fix.jsonl, preferred_fix_review.csv (every line whose label changed)
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "shared"))
from label_llm import GUIDE_VERSION, SYSTEM, check, user_message  # noqa: E402

FIX_VERSION = "line-label-prompt-v4+preferred-reminder"
LABELS = ROOT / "data/labels/lines"
PREFERRED = re.compile(r"\b(bonus|nice[\s-]to[\s-]haves?|preferred|desired|good to have|great to have|"
                       r"would be a plus|a plus|plus)\b", re.I)
NOT_PREFERRED = re.compile(r"\b(scheme|incentive|salary|compensation|pay|equity|benefits?)\b", re.I)
REMINDER = ("Note: some lines below sit under a section for preferred or bonus qualifications ({headings}). "
            "Being optional does not change the label: apply exactly the same rule as for required qualifications. "
            "A concrete skill, tool, method, domain knowledge, degree or experience type is 1 even when it is only "
            "a plus. Soft skills, traits, interests, motivation and vague wording stay 0.")


def is_preferred_heading(h: str) -> bool:
    h = (h or "").strip()
    return bool(h) and len(h.split()) <= 8 and bool(PREFERRED.search(h)) and not NOT_PREFERRED.search(h)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", default=os.environ.get("OPENAI_MODEL"))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, help="only the first N jobs (trial run)")
    ap.add_argument("--dry-run", action="store_true", help="list the jobs and lines, call nothing")
    ap.add_argument("--offline", action="store_true", help="no LLM: label every line 1 (tests the plumbing)")
    args = ap.parse_args()

    rows = []
    for name in ("lines.jsonl", "extra_lines.jsonl"):
        p = LABELS / name
        if p.exists():
            rows += [json.loads(x) for x in p.read_text(encoding="utf-8").splitlines() if x.strip()]
    v4 = {}
    for x in (LABELS / "labels_llm.jsonl").read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            if d.get("guide_version") == GUIDE_VERSION and d.get("model") != "offline":
                v4[d["line_id"]] = d

    by_job = defaultdict(list)
    for r in rows:
        by_job[r["job_id"]].append(r)
    targets = {}   # job_id -> line_ids under preferred headings
    for jid, rs in by_job.items():
        ids = [r["line_id"] for r in rs if not r["is_heading"] and is_preferred_heading(r["section_heading"])]
        if ids and all(r["line_id"] in v4 for r in rs):
            targets[jid] = set(ids)
    job_ids = sorted(targets)[: args.limit] if args.limit else sorted(targets)
    split_of = {jid: by_job[jid][0]["split"] for jid in job_ids}
    n_lines = sum(len(targets[j]) for j in job_ids)
    print(f"{len(job_ids)} jobs with preferred-type sections, {n_lines} lines to re-ask; by split: "
          f"{dict(Counter(split_of.values()))}")
    if args.dry_run:
        heads = Counter(r["section_heading"].strip() for j in job_ids for r in by_job[j] if r["line_id"] in targets[j])
        print("headings:", "; ".join(f"{h} ({n})" for h, n in heads.most_common(40)))
        return 0

    if args.offline:
        model = "offline"
        def call_json(messages, model):  # noqa: E306
            nums = [int(m) for m in re.findall(r"^L(\d+):", messages[1]["content"], re.M)]
            return {"labels": [{"line": n, "label": 1} for n in nums]}
    else:
        os.environ.setdefault("LLM_CACHE_DIR", str(HERE / ".cache"))
        from llm_client import call_json  # loads the repo .env
        model = args.model or os.environ.get("OPENAI_MODEL")
        if not model:
            print("Set OPENAI_MODEL (in .env) or pass --model.", file=sys.stderr)
            return 2

    out_path = LABELS / "labels_llm_fix.jsonl"
    fixes = {}
    if out_path.exists():   # keep earlier results; a rerun only fills in failed jobs (cache makes repeats free)
        for x in out_path.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                if d.get("model") == model:   # rows from another model (or an offline test) are dropped
                    fixes[d["line_id"]] = d

    def work(jid):
        lines = by_job[jid]
        job = {"title": lines[0]["title"], "company": lines[0]["company"]}
        heads = sorted({r["section_heading"].strip() for r in lines if r["line_id"] in targets[jid]})
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": user_message(job, lines) + "\n\n"
                     + REMINDER.format(headings=", ".join(f'"{h}"' for h in heads))}]
        try:
            got, problems = check(call_json(messages, model), lines)
            if problems:
                messages.append({"role": "user", "content": "Your answer had problems: " + "; ".join(problems[:10])
                                 + ". Return the complete JSON again, one entry for every line."})
                got, problems = check(call_json(messages, model), lines)
            return jid, got, problems
        except Exception as exc:
            return jid, {}, [f"call failed: {type(exc).__name__}: {str(exc)[:120]}"]

    failed, done = {}, 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(work, j) for j in job_ids]):
            jid, got, problems = fut.result()
            changed = 0
            for r in by_job[jid]:
                if r["line_id"] in targets[jid] and r["line_no"] in got:
                    before = int(v4[r["line_id"]]["label_llm"])
                    fixes[r["line_id"]] = {"line_id": r["line_id"], "label_llm": got[r["line_no"]], "before": before,
                                           "model": model, "guide_version": GUIDE_VERSION, "prompt_version": FIX_VERSION}
                    changed += got[r["line_no"]] != before
            if problems:
                failed[jid] = problems
            done += 1
            print(f"[{done}/{len(job_ids)}] {jid}: {len(targets[jid])} preferred lines, {changed} changed"
                  + (f"  PROBLEMS: {'; '.join(problems[:2])}" if problems else ""), flush=True)

    tmp = out_path.with_suffix(".jsonl.tmp")
    with open(tmp, "w", encoding="utf-8") as f:
        for d in fixes.values():
            f.write(json.dumps(d, ensure_ascii=False) + "\n")
    tmp.replace(out_path)

    meta = {r["line_id"]: r for r in rows}
    with open(LABELS / "preferred_fix_review.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["split", "line_id", "company", "title", "section_heading", "text", "v4", "fixed", "your_check"])
        for i, d in sorted(fixes.items(), key=lambda kv: (meta[kv[0]]["split"], kv[0])):
            if d["label_llm"] != d["before"]:
                m = meta[i]
                w.writerow([m["split"], i, m["company"], m["title"][:50], m["section_heading"], m["text"],
                            d["before"], d["label_llm"], ""])

    print("\nChanges by split (only lines under preferred-type headings):")
    for sp in ("train", "val", "test", "extra"):
        ds = [d for i, d in fixes.items() if meta[i]["split"] == sp and d.get("model") == model]
        if ds:
            print(f"  {sp:5s}: {len(ds)} lines, 0->1 {sum(d['before'] == 0 and d['label_llm'] == 1 for d in ds)}, "
                  f"1->0 {sum(d['before'] == 1 and d['label_llm'] == 0 for d in ds)}, "
                  f"positive rate {sum(d['before'] for d in ds) / len(ds):.2f} -> {sum(d['label_llm'] for d in ds) / len(ds):.2f}")
    gold_path = LABELS / "test_draft.csv"
    if gold_path.exists():
        with open(gold_path, encoding="utf-8-sig") as f:
            gold = {r["line_id"]: int(r["label_human"]) for r in csv.DictReader(f)}
        both = [i for i in fixes if i in gold]
        if both:
            def acc(key):
                return sum((fixes[i][key] if key == "before" else fixes[i]["label_llm"]) == gold[i] for i in both)
            pos = [i for i in both if gold[i] == 1]
            print(f"\nTest check against human gold, {len(both)} preferred-section lines ({len(pos)} gold positive):")
            print(f"  v4 labels   : agree {acc('before')}/{len(both)}, recall {sum(fixes[i]['before'] for i in pos)}/{len(pos)}")
            print(f"  fixed labels: agree {acc('fixed')}/{len(both)}, recall {sum(fixes[i]['label_llm'] for i in pos)}/{len(pos)}")
    if failed:
        print(f"\n{len(failed)} jobs failed; rerun the same command to retry them:")
        for jid, p in list(failed.items())[:10]:
            print(f"  {jid}: {'; '.join(p[:2])}")
    print(f"\nWrote {out_path} and {LABELS / 'preferred_fix_review.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
