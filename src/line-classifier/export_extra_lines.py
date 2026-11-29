"""Clean, de-duplicate and sample extra job descriptions, then export their lines for LLM labeling.

Input: data/training_data/filtered_3802_jobs.json (Jasper's broad pool, unlabeled).
Output rows have the same fields as lines.jsonl, with split = "extra". Extra lines are only ever used
for training; val and test stay the original snapshot jobs, so results remain comparable.

Cleaning:
  1. drop repeated JD texts (description_sha256), keep the first
  2. drop jobs that overlap the 239-job snapshot (same ATS id, same company + title, or near-duplicate text:
     8-word shingle Jaccard >= --dup-jaccard against any snapshot job), so no test or val posting leaks into
     training. Company boilerplate alone gives Jaccard up to ~0.4, so 0.5 only catches reposts and copies.
  3. turn SmartRecruiters section keys ("jobDescription") into readable headings ("Job Description")
  4. strip leftover HTML: most Greenhouse texts in the pool were double-escaped, so after one unescape they
     still hold tags (<p>, <li>, <div class=...>). We parse them again, break lines at block tags and mark
     <li> items as bullets
  5. drop very long postings (> --max-lines lines), which make one LLM call per job unreliable
  5. keep only data / ML / analytics titles (the broad pool also has e.g. "Data Entry Officer")
Sampling (deterministic): up to 60% early-career titles (intern, new grad, entry, junior, associate, "I"; scarce, so
up to --early-per-company per company), the rest other titles, at most --per-company per company.

Run from the repository root:
    uv run --project src/line-classifier python src/line-classifier/export_extra_lines.py --n 300

Outputs (data/labels/lines/): extra_lines.jsonl, extra_jobs.json, extra_summary.txt
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from html.parser import HTMLParser
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schemas"))
sys.path.insert(0, str(ROOT / "src" / "jd-parser"))
import clause_router as cr  # noqa: E402

EXPORT_VERSION = "extra-export-v2"   # v2: HTML cleaned; job ids use the "x2:" prefix so v1 labels never match
SEED = "careergraph-ms3-extra"
POOL = ROOT / "data/training_data/filtered_3802_jobs.json"
SNAPSHOT = ROOT / "data/jobs/job.json"
OUT = ROOT / "data/labels/lines"

EARLY = re.compile(r"\b(intern(ship)?s?|co-?op|new[\s-]?grad(uate)?|graduate|entry[\s-]?level|early[\s-]?career|"
                   r"junior|jr\.?|associate|university|campus|apprentice|residency|fellow(ship)?)\b|\b[A-Za-z]+ I\b(?!I)", re.I)
SENIOR = re.compile(r"\b(senior|sr\.?|staff|lead|principal|manager|director|head|vp|chief|architect)\b|\bI{2,3}\b|\b[2-9]\b", re.I)
ROLE = re.compile(r"data scien|machine learning|\bml\b|data analy|analytics|data engineer|analytics engineer|"
                  r"business intelligence|\bbi\b|statistic|quantitative|research scientist|applied scientist|"
                  r"\bai\b|artificial intelligence|deep learning|nlp|computer vision|decision scien", re.I)
SR_HEADINGS = {"companyDescription": "Company Description", "jobDescription": "Job Description",
               "qualifications": "Qualifications", "additionalInformation": "Additional Information",
               "videos": "Videos"}


TAG = re.compile(r"</?[a-zA-Z][^>]*>")


class _Text(HTMLParser):
    BREAK = {"p", "div", "ul", "ol", "br", "h1", "h2", "h3", "h4", "h5", "h6", "tr", "table", "section"}

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.parts = []

    def handle_starttag(self, tag, attrs):
        if tag == "li":
            self.parts.append("\n• ")
        elif tag in self.BREAK:
            self.parts.append("\n")

    def handle_endtag(self, tag):
        if tag == "li" or tag in self.BREAK:
            self.parts.append("\n")

    def handle_data(self, data):
        self.parts.append(data)


def clean_html(text: str) -> str:
    """Turn leftover HTML into plain lines; text without tags is returned unchanged."""
    if not TAG.search(text):
        return text
    parser = _Text()
    parser.feed(text)
    parser.close()
    lines = [re.sub(r"\s+", " ", ln).strip() for ln in "".join(parser.parts).splitlines()]
    return "\n".join(ln for ln in lines if ln and ln != "•")


def shingles(text: str, k: int = 8) -> set[str]:
    w = re.findall(r"\w+", text.lower())
    return {" ".join(w[i:i + k]) for i in range(max(0, len(w) - k + 1))}


def norm(text: str, n: int = 400) -> str:
    return " ".join(text.lower().split())[:n]


def rank(key: str) -> str:
    return hashlib.sha256(f"{SEED}:{key}".encode()).hexdigest()


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--n", type=int, default=300, help="jobs to sample")
    ap.add_argument("--early-share", type=float, default=0.6)
    ap.add_argument("--per-company", type=int, default=3)
    ap.add_argument("--early-per-company", type=int, default=6, help="early-career titles are scarce: allow more per company")
    ap.add_argument("--max-lines", type=int, default=120)
    ap.add_argument("--dup-jaccard", type=float, default=0.5)
    args = ap.parse_args()

    pool = json.loads(POOL.read_text(encoding="utf-8"))
    snap = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    snap_ids = {(o["source"].get("ats"), str(o["source"].get("source_job_id"))) for o in snap}
    snap_ct = {(o["company"].lower().strip(), o["title"].lower().strip()) for o in snap}
    snap_sh = [shingles(o["description_text"]) for o in snap]
    index = defaultdict(set)
    for i, sh in enumerate(snap_sh):
        for g in sh:
            index[g].add(i)

    def max_jaccard(text: str) -> float:
        sh = shingles(text)
        hits = Counter(i for g in sh for i in index.get(g, ()))
        return max((n / len(sh | snap_sh[i]) for i, n in hits.items()), default=0.0)

    dropped = Counter()
    seen, kept = set(), []
    n_html = 0
    for j in pool:
        cleaned = clean_html(j["description"])
        if cleaned != j["description"]:
            n_html += 1
            j = {**j, "description": cleaned}
        if j["description_sha256"] in seen:
            dropped["duplicate text"] += 1
            continue
        seen.add(j["description_sha256"])
        if (j["provider"], str(j["requisition_id"])) in snap_ids:
            dropped["overlap: same ATS id as snapshot"] += 1
            continue
        if (j["company"].lower().strip(), j["title"].lower().strip()) in snap_ct:
            dropped["overlap: same company + title as snapshot"] += 1
            continue
        if max_jaccard(j["description"]) >= args.dup_jaccard:
            dropped["overlap: near-duplicate text of a snapshot job"] += 1
            continue
        lines = [ln for ln in j["description"].splitlines() if ln.strip()]
        if len(lines) > args.max_lines:
            dropped[f"longer than {args.max_lines} lines"] += 1
            continue
        if not ROLE.search(j["title"]):
            dropped["title outside data / ML / analytics roles"] += 1
            continue
        early = bool(EARLY.search(j["title"])) and not SENIOR.search(j["title"])
        kept.append({**j, "_early": early})

    # Deterministic, company-capped sampling
    def take(cands, k, per_company):
        out, by_co = [], Counter()
        for j in sorted(cands, key=lambda j: rank(f"{j['provider']}:{j['requisition_id']}")):
            if len(out) >= k:
                break
            if by_co[j["company"]] >= per_company:
                continue
            by_co[j["company"]] += 1
            out.append(j)
        return out, by_co

    n_early = round(args.n * args.early_share)
    early, by_co = take([j for j in kept if j["_early"]], n_early, args.early_per_company)
    rest_cands = [j for j in kept if not j["_early"]]
    other, _ = take(rest_cands, args.n - len(early), args.per_company)
    sample = early + other

    rows = []
    for j in sample:
        jid = f"x2:{j['provider']}:{j['requisition_id']}"
        text = j["description"]
        if j["provider"] == "smartrecruiters":
            text = "\n".join(SR_HEADINGS.get(ln.strip(), ln) for ln in text.splitlines())
        heading_text, heading_kind = "", ""
        for number, raw in enumerate(text.splitlines(), 1):
            if not raw.strip():
                continue
            had_bullet = bool(cr._BULLET.match(raw.strip()))
            line = cr._BULLET.sub("", raw.strip()).strip()
            if not line:
                continue
            kind = cr._heading(line)
            rows.append({
                "export_version": EXPORT_VERSION, "line_id": f"{jid}#L{number}", "job_id": jid, "line_no": number,
                "split": "extra", "role_family": "", "level": "early" if j["_early"] else "other",
                "company": j["company"], "title": j["title"], "text": line,
                "section_heading": heading_text, "section_kind": heading_kind,
                "is_heading": int(kind is not None), "had_bullet": int(had_bullet), "n_words": len(line.split()),
                "n_chars": len(line), "ends_with_colon": int(line.rstrip().endswith((":", "："))),
                "has_digit": int(bool(re.search(r"\d", line))),
                "parser_kept": None, "parser_priority": "", "parser_req_ids": "",
                "gold_from_hand_labels": "", "suspicious": "", "label_llm": "", "label_human": "", "notes": "",
                "source_url": j["official_url"], "description_sha256": j["description_sha256"],
            })
            if kind is not None:
                heading_text, heading_kind = line, kind

    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / "extra_lines.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (OUT / "extra_jobs.json").write_text(json.dumps(
        [{"job_id": f"x2:{j['provider']}:{j['requisition_id']}", "company": j["company"], "title": j["title"],
          "provider": j["provider"], "early_career": j["_early"], "official_url": j["official_url"],
          "description_sha256": j["description_sha256"], "source_checked_at": j.get("source_checked_at")}
         for j in sample], ensure_ascii=False, indent=2), encoding="utf-8")

    summary = [f"{EXPORT_VERSION}: pool {len(pool)} jobs -> {len(kept)} after cleaning -> sampled {len(sample)}",
               f"HTML cleaned in {n_html} pool descriptions; lines still containing tags: "
               f"{sum(bool(TAG.search(r['text'])) for r in rows)}",
               "dropped: " + ", ".join(f"{k} {v}" for k, v in dropped.most_common()),
               f"eligible early-career titles: {sum(j['_early'] for j in kept)}; other: {sum(not j['_early'] for j in kept)}",
               f"sampled early-career {len(early)}, other {len(other)}; companies {len({j['company'] for j in sample})}",
               f"lines {len(rows)} (median per job {sorted(Counter(r['job_id'] for r in rows).values())[len(sample)//2]})",
               "providers: " + str(dict(Counter(j['provider'] for j in sample))),
               "example early-career titles: " + "; ".join(j["title"] for j in early[:8]),
               "example other titles: " + "; ".join(j["title"] for j in other[:8])]
    (OUT / "extra_summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))
    print(f"Wrote {OUT / 'extra_lines.jsonl'}, extra_jobs.json, extra_summary.txt")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
