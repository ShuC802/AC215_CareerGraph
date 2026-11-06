"""Export every non-empty JD line as one row, for labeling and training the line classifier.

Task: given one line of a job description, is it a real applicant requirement?
Each row records what the current rule parser did with the line (the baseline),
simple features, a fixed train/val/test split by job, and empty columns for labels.

Run from the repository root:
    uv run --project src/api-service python src/line-classifier/export_lines.py

Outputs (data/labels/lines/):
    lines.csv     one row per line; open in Excel / Google Sheets to label
    lines.jsonl   same rows, for code
    summary.txt   counts per split and the most frequent suspicious lines
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schemas"))
sys.path.insert(0, str(ROOT / "src" / "jd-parser"))

import clause_router as cr  # noqa: E402  (reuse the parser's own heading and bullet rules)

EXPORT_VERSION = "line-export-v1"
SEED = "careergraph-ms3"
TEST_SHARE, VAL_SHARE = 0.15, 0.15

# Lines that are often wrongly kept, or wrongly skipped. Only used to order human review.
NOISE_WORDS = re.compile(
    r"\b(shift|hours per week|benefits?|salary|compensation|pay range|equal opportunity|accommodation|"
    r"about (us|the company)|our values|#li|perks|401\(k\)|pto|bonus|equity|insurance)\b", re.I)
REQUIREMENT_WORDS = re.compile(
    r"\b(experience (with|in)|proficien\w*|familiar\w*|knowledge of|ability to|degree|bachelor|master|phd|"
    r"years? of|must|required|preferred|strong\b|skills? in)\b", re.I)


def norm(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def split_of(job_id: str, role: str, ranks: dict[str, dict[str, int]], sizes: Counter) -> str:
    """Stable split by job, stratified by role family: test first, then val, then train."""
    rank, n = ranks[role][job_id], sizes[role]
    if rank < round(n * TEST_SHARE):
        return "test"
    if rank < round(n * (TEST_SHARE + VAL_SHARE)):
        return "val"
    return "train"


def overlaps(line: str, quotes: list[tuple[str, str, str]]) -> list[tuple[str, str]]:
    """Requirement (id, priority) pairs whose quote contains this line or is contained in it."""
    key = norm(line)
    if len(key) < 2:
        return []
    return [(rid, pri) for rid, pri, q in quotes if key in q or (len(q) >= 8 and q in key)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--jobs", default=ROOT / "data/jobs/job.json", type=Path)
    ap.add_argument("--parses", default=ROOT / "data/processed/jd_requirements.jsonl", type=Path)
    ap.add_argument("--gold", default=ROOT / "data/labels/jd_requirements", type=Path)
    ap.add_argument("--out", default=ROOT / "data/labels/lines", type=Path)
    args = ap.parse_args()

    jobs = json.loads(args.jobs.read_text(encoding="utf-8"))
    parses = {}
    for line in args.parses.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            parses[d["job_id"]] = d
    gold = {}
    for f in sorted(args.gold.glob("*.json")):
        d = json.loads(f.read_text(encoding="utf-8"))
        gold[d["job_id"]] = d

    # Stable, stratified split. The hand-labeled jobs always go to test.
    by_role = defaultdict(list)
    for j in jobs:
        by_role[j["role_family"]].append(j["job_id"])
    ranks, sizes = {}, Counter()
    for role, ids in by_role.items():
        free = sorted((i for i in ids if i not in gold),
                      key=lambda i: hashlib.sha256(f"{SEED}:{i}".encode()).hexdigest())
        ordered = [i for i in ids if i in gold] + free
        ranks[role] = {i: r for r, i in enumerate(ordered)}
        sizes[role] = len(ordered)

    rows = []
    for j in jobs:
        jid = j["job_id"]
        parse = parses.get(jid, {"requirements": [], "parser_version": None})
        quotes = [(r["id"], r["priority"], norm(r["source_quote"])) for r in parse["requirements"]]
        gold_quotes = [(r["id"], r["priority"], norm(r["source_quote"])) for r in gold[jid]["requirements"]] \
            if jid in gold else None
        heading_text, heading_kind = "", ""
        lines = j["description_text"].splitlines()
        for number, raw in enumerate(lines, 1):
            if not raw.strip():
                continue
            had_bullet = bool(cr._BULLET.match(raw.strip()))
            text = cr._BULLET.sub("", raw.strip()).strip()
            if not text:
                continue
            kind = cr._heading(text)
            is_heading = kind is not None
            hits = overlaps(text, quotes)
            priorities = sorted({p for _, p in hits})
            row = {
                "line_id": f"{jid}#L{number}",
                "job_id": jid,
                "line_no": number,
                "split": split_of(jid, j["role_family"], ranks, sizes),
                "role_family": j["role_family"],
                "level": j["level"],
                "company": j["company"],
                "title": j["title"],
                "text": text,
                # context the parser saw (the most recent heading above this line)
                "section_heading": heading_text,
                "section_kind": heading_kind,
                # simple features
                "is_heading": int(is_heading),
                "had_bullet": int(had_bullet),
                "n_words": len(text.split()),
                "n_chars": len(text),
                "ends_with_colon": int(text.rstrip().endswith((":", "："))),
                "has_digit": int(bool(re.search(r"\d", text))),
                # baseline: what the current rule parser kept
                "parser_kept": int(bool(hits)),
                "parser_priority": "|".join(priorities),
                "parser_req_ids": "|".join(rid for rid, _ in hits),
                # gold from the five hand-labeled jobs (blank elsewhere)
                "gold_from_hand_labels": "" if gold_quotes is None else int(bool(overlaps(text, gold_quotes))),
                # review hints
                "suspicious": "",
                # to be filled
                "label_llm": "",
                "label_human": "",
                "notes": "",
            }
            if row["parser_kept"] and (is_heading or row["n_words"] <= 3 or row["ends_with_colon"]
                                       or NOISE_WORDS.search(text)):
                row["suspicious"] = "kept_but_looks_like_noise"
            elif not row["parser_kept"] and not is_heading and REQUIREMENT_WORDS.search(text) \
                    and heading_kind not in {"responsibility", "discard"}:
                row["suspicious"] = "skipped_but_looks_like_requirement"
            rows.append(row)
            if is_heading:
                heading_text, heading_kind = text, kind

    args.out.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with open(args.out / "lines.csv", "w", newline="", encoding="utf-8-sig") as f:   # utf-8-sig: opens cleanly in Excel
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(args.out / "lines.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps({"export_version": EXPORT_VERSION, **r}, ensure_ascii=False) + "\n")

    # Summary
    split_jobs = defaultdict(set)
    for r in rows:
        split_jobs[r["split"]].add(r["job_id"])
    out = [f"{EXPORT_VERSION}: {len(rows)} lines from {len(jobs)} jobs", ""]
    out.append("split   jobs  lines  parser_kept  suspicious")
    for s in ("train", "val", "test"):
        rs = [r for r in rows if r["split"] == s]
        out.append(f"{s:6} {len(split_jobs[s]):5} {len(rs):6} {sum(r['parser_kept'] for r in rs):12} "
                   f"{sum(bool(r['suspicious']) for r in rs):11}")
    out.append("")
    out.append("test-set role families: " + str(dict(Counter(j['role_family'] for j in jobs
                                                         if j['job_id'] in split_jobs['test']))))
    g = [r for r in rows if r["gold_from_hand_labels"] != ""]
    if g:
        tp = sum(1 for r in g if r["parser_kept"] and r["gold_from_hand_labels"])
        fp = sum(1 for r in g if r["parser_kept"] and not r["gold_from_hand_labels"])
        fn = sum(1 for r in g if not r["parser_kept"] and r["gold_from_hand_labels"])
        out.append(f"baseline on the 5 hand-labeled jobs ({len(g)} lines): kept-but-not-gold {fp}, "
                   f"gold-but-skipped {fn}, agree-kept {tp}")
    out.append("")
    for kind in ("kept_but_looks_like_noise", "skipped_but_looks_like_requirement"):
        c = Counter(r["text"][:70] for r in rows if r["suspicious"] == kind)
        out.append(f"{kind}: {sum(c.values())} lines; most frequent:")
        out += [f"  {n:3}  {t}" for t, n in c.most_common(15)]
        out.append("")
    (args.out / "summary.txt").write_text("\n".join(out), encoding="utf-8")
    print("\n".join(out))
    print(f"Wrote {args.out / 'lines.csv'} and lines.jsonl")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
