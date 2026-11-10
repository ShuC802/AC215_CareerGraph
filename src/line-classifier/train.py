"""Train the line classifier: is this JD line worth checking against a resume? (1 = yes, 0 = no)

Feature groups (no API calls; choose with --features, default: all except parser):
    text     TF-IDF of the line: word 1-2 grams + character 3-5 grams
    heading  TF-IDF of the section heading above the line
    simple   is_heading, bullet, ends with colon, has digit, log(words), fragment (<= 2 words or < 4 letters)
    context  the parser's section kind (required / preferred / responsibility / discard / logistics / none),
             relative position in the posting, lines since the heading, previous line is a heading
    cues     the rule parser's own regex signals: applicant gate words (degree, visa, location, ...),
             explicit requirement wording ("experience with", "proficiency in"), optional wording ("a plus"),
             logistics prefix ("Location:"), boilerplate (EEO, salary ranges)
    parser   the rule parser's final keep / skip decision (the model then learns to correct the parser)

Labels: train/val use LLM labels (labels_llm.jsonl). The human test set is never used here.
Model selection: --sweep picks C by 5-fold cross-validation grouped by job on the training split.
The decision threshold is chosen on val (best precision with val recall >= --min-recall).

Run from the repository root:
    uv run --project src/line-classifier python src/line-classifier/train.py --sweep
    uv run --project src/line-classifier python src/line-classifier/train.py --features text,heading,simple --name ablation-basic
    uv run --project src/line-classifier python src/line-classifier/train.py --sweep --wandb

Outputs (out/line-classifier/<name>/): model.joblib, predictions.jsonl (all splits), metrics.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from pathlib import Path

import joblib
import numpy as np
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schemas"))
sys.path.insert(0, str(ROOT / "src" / "jd-parser"))
import clause_router as cr  # noqa: E402  (reuse the parser's regex signals as features)

LINES = ROOT / "data/labels/lines/lines.jsonl"
LLM_LABELS = ROOT / "data/labels/lines/labels_llm.jsonl"
LLM_FIX = ROOT / "data/labels/lines/labels_llm_fix.jsonl"   # relabel_preferred.py overrides
EXTRA_LINES = ROOT / "data/labels/lines/extra_lines.jsonl"
MODEL_VERSION = "line-clf-tfidf-lr-v2"
ALL_GROUPS = ["text", "heading", "simple", "context", "cues", "parser"]
DEFAULT_GROUPS = "text,heading,simple,context,cues"
KINDS = ["required", "preferred", "responsibility", "discard", "logistics", ""]


def load_rows(labels: str, guide: str | None, extra: int = 0, fix: bool = True) -> list[dict]:
    rows = [json.loads(x) for x in LINES.read_text(encoding="utf-8").splitlines() if x.strip()]
    if extra:
        if not EXTRA_LINES.exists():
            raise SystemExit("extra_lines.jsonl not found: run export_extra_lines.py and label_llm.py first")
        rows += [json.loads(x) for x in EXTRA_LINES.read_text(encoding="utf-8").splitlines() if x.strip()]
    # per-job context: relative position, lines since heading, previous line is a heading
    by_job = defaultdict(list)
    for r in rows:
        by_job[r["job_id"]].append(r)
    for job_rows in by_job.values():
        n = len(job_rows)
        since, prev_heading = 0, 0
        for k, r in enumerate(job_rows):
            r["rel_pos"] = k / max(1, n - 1)
            r["since_heading"] = since
            r["prev_is_heading"] = prev_heading
            since = 0 if r["is_heading"] else since + 1
            prev_heading = r["is_heading"]
    if labels == "parser":                      # smoke test only: imitates the parser
        for r in rows:
            r["y"] = int(r["parser_kept"])
        return rows
    llm = {}
    for x in LLM_LABELS.read_text(encoding="utf-8").splitlines():
        if x.strip():
            d = json.loads(x)
            if (guide is None or d.get("guide_version") == guide) and d.get("model") != "offline":
                llm[d["line_id"]] = int(d["label_llm"])
    if fix and LLM_FIX.exists():   # preferred-section relabels replace the v4 labels of those lines
        n = 0
        for x in LLM_FIX.read_text(encoding="utf-8").splitlines():
            if x.strip():
                d = json.loads(x)
                if (guide is None or d.get("guide_version") == guide) and d.get("model") != "offline":
                    n += int(llm.get(d["line_id"]) != int(d["label_llm"]))
                    llm[d["line_id"]] = int(d["label_llm"])
        print(f"label fix: {n} labels changed by relabel_preferred.py (turn off with --no-fix)")
    for r in rows:
        r["y"] = llm.get(r["line_id"])
    if extra:
        # Use the first N fully labeled extra jobs in a fixed order (learning curve: --extra 100, 200, ...)
        by_job = defaultdict(list)
        for r in rows:
            if r["split"] == "extra":
                by_job[r["job_id"]].append(r)
        complete = sorted((j for j, rs in by_job.items() if all(r["y"] is not None for r in rs)),
                          key=lambda j: __import__("hashlib").sha256(f"curve:{j}".encode()).hexdigest())
        chosen = set(complete if extra < 0 else complete[:extra])
        if extra > 0 and len(chosen) < extra:
            print(f"note: only {len(chosen)} extra jobs are fully labeled (asked for {extra})")
        for r in rows:
            if r["split"] == "extra":
                r["split"] = "train" if r["job_id"] in chosen else "extra_unused"
    return rows


def cue_values(text: str) -> list[float]:
    return [float(bool(cr._GATE.search(text))), float(bool(cr._APPLICANT_GATE.search(text))),
            float(bool(cr._EXPLICIT.search(text))), float(bool(cr._OPTIONAL.search(text))),
            float(bool(cr._LOGISTICS.match(text))), float(bool(cr._BOILERPLATE.search(text)))]


CUE_NAMES = ["cue:gate", "cue:applicant_gate", "cue:explicit", "cue:optional", "cue:logistics", "cue:boilerplate"]


class Features:
    def __init__(self, groups: list[str], max_features: int, min_df: int):
        self.groups = groups
        self.words = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, max_features=max_features, sublinear_tf=True)
        self.chars = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=min_df + 1,
                                     max_features=max_features, sublinear_tf=True)
        self.heading = TfidfVectorizer(ngram_range=(1, 2), min_df=min_df, sublinear_tf=True)

    def _dense(self, rows):
        out = []
        for r in rows:
            v = []
            if "simple" in self.groups:
                letters = len(re.findall(r"[A-Za-z]", r["text"]))
                v += [float(r["is_heading"]), float(r["had_bullet"]), float(r["ends_with_colon"]),
                      float(r["has_digit"]), float(np.log1p(r["n_words"])), float(r["n_words"] <= 2 or letters < 4)]
            if "context" in self.groups:
                v += [float(r["section_kind"] == k) for k in KINDS]
                v += [float(r["rel_pos"]), float(np.log1p(r["since_heading"])), float(r["prev_is_heading"])]
            if "cues" in self.groups:
                v += cue_values(r["text"])
            if "parser" in self.groups:
                v += [float(r["parser_kept"])]
            out.append(v)
        return csr_matrix(np.array(out)) if out and out[0] else None

    def _blocks(self, rows, fit: bool):
        text = [r["text"] for r in rows]
        head = [r["section_heading"] or "(none)" for r in rows]
        blocks = []
        if "text" in self.groups:
            blocks += [self.words.fit_transform(text) if fit else self.words.transform(text),
                       self.chars.fit_transform(text) if fit else self.chars.transform(text)]
        if "heading" in self.groups:
            blocks.append(self.heading.fit_transform(head) if fit else self.heading.transform(head))
        dense = self._dense(rows)
        if dense is not None:
            blocks.append(dense)
        return hstack(blocks).tocsr()

    def fit_transform(self, rows):
        return self._blocks(rows, fit=True)

    def transform(self, rows):
        return self._blocks(rows, fit=False)

    def names(self):
        n = []
        if "text" in self.groups:
            n += [f"w:{t}" for t in self.words.get_feature_names_out()] + [f"c:{t}" for t in self.chars.get_feature_names_out()]
        if "heading" in self.groups:
            n += [f"h:{t}" for t in self.heading.get_feature_names_out()]
        if "simple" in self.groups:
            n += ["is_heading", "had_bullet", "ends_with_colon", "has_digit", "log_words", "fragment"]
        if "context" in self.groups:
            n += [f"kind:{k or 'none'}" for k in KINDS] + ["rel_pos", "log_since_heading", "prev_is_heading"]
        if "cues" in self.groups:
            n += CUE_NAMES
        if "parser" in self.groups:
            n += ["parser_kept"]
        return n


def scores(y, pred):
    return {"precision": round(precision_score(y, pred, zero_division=0), 4),
            "recall": round(recall_score(y, pred, zero_division=0), 4),
            "f1": round(f1_score(y, pred, zero_division=0), 4),
            "n": int(len(y)), "positives": int(sum(y))}


THRESHOLD_GRID = np.round(np.concatenate([np.arange(0.05, 0.96, 0.01), np.arange(0.955, 0.9951, 0.005)]), 3)


def pick_threshold(y, s, min_recall: float) -> tuple[float, bool]:
    """Shared rule for all models: the threshold with the best val precision among those with val recall >= min_recall.
    Grid 0.05-0.95 in steps of 0.01, then 0.955-0.995 in steps of 0.005 (fine-tuned models put many scores near 1).
    Returns (threshold, found); if no threshold reaches the recall floor, 0.5."""
    best = (0.5, -1.0)
    for t in THRESHOLD_GRID:
        p = (s >= t).astype(int)
        r, pr = recall_score(y, p, zero_division=0), precision_score(y, p, zero_division=0)
        if r >= min_recall and pr > best[1]:
            best = (float(t), pr)
    return best[0], best[1] >= 0


def fit(rows, groups, C, max_features, min_df):
    feats = Features(groups, max_features, min_df)
    X, y = feats.fit_transform(rows), np.array([r["y"] for r in rows])
    clf = LogisticRegression(C=C, class_weight="balanced", max_iter=4000)
    clf.fit(X, y)
    return feats, clf


def grouped_cv(rows, groups, C, max_features, min_df, folds=5):
    """F1 at threshold 0.5, 5 folds grouped by job (lines of one posting never split across folds)."""
    jobs = np.array([r["job_id"] for r in rows])
    f1s = []
    for tr, te in GroupKFold(n_splits=folds).split(rows, groups=jobs):
        feats, clf = fit([rows[i] for i in tr], groups, C, max_features, min_df)
        Xte = feats.transform([rows[i] for i in te])
        yte = np.array([rows[i]["y"] for i in te])
        f1s.append(f1_score(yte, clf.predict(Xte), zero_division=0))
    return float(np.mean(f1s)), float(np.std(f1s))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--labels", choices=["llm", "parser"], default="llm", help="'parser' is only a smoke test")
    ap.add_argument("--extra", type=int, default=0,
                    help="add N LLM-labeled extra jobs (Jasper's pool) to training; -1 = all labeled ones")
    ap.add_argument("--guide", default="line-guide-v2")
    ap.add_argument("--no-fix", action="store_true", help="ignore labels_llm_fix.jsonl (preferred-section relabels)")
    ap.add_argument("--features", default=DEFAULT_GROUPS, help=f"comma list from {ALL_GROUPS}")
    ap.add_argument("--with-parser", action="store_true", help="shortcut: add the 'parser' feature group")
    ap.add_argument("--C", type=float, default=2.0)
    ap.add_argument("--sweep", action="store_true", help="choose C from 0.25..16 by grouped 5-fold CV on train")
    ap.add_argument("--cv", action="store_true", help="also report grouped 5-fold CV F1 at the final C (for ablations)")
    ap.add_argument("--max-features", type=int, default=20000)
    ap.add_argument("--min-df", type=int, default=3, help="ignore n-grams seen in fewer lines (limits job-specific words)")
    ap.add_argument("--min-recall", type=float, default=0.85)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "out/line-classifier")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    groups = [g.strip() for g in args.features.split(",") if g.strip()]
    if args.with_parser and "parser" not in groups:
        groups.append("parser")
    bad = set(groups) - set(ALL_GROUPS)
    if bad:
        print(f"Unknown feature groups: {sorted(bad)}")
        return 2

    if args.extra and "parser" in groups:
        print("The 'parser' feature group needs the rule parser's decision, which extra jobs do not have.")
        return 2
    rows = load_rows(args.labels, args.guide if args.labels == "llm" else None, args.extra,
                     fix=not args.no_fix)
    train = [r for r in rows if r["split"] == "train" and r["y"] is not None]
    val = [r for r in rows if r["split"] == "val" and r["y"] is not None]
    missing = sum(1 for r in rows if r["split"] in ("train", "val") and r["y"] is None)
    n_extra_jobs = len({r["job_id"] for r in train if r["job_id"].startswith(("x:", "x2:"))})
    if len(train) < 50 or len(val) < 20:
        print(f"Not enough labeled lines yet (train {len(train)}, val {len(val)}). Run label_llm.py first.")
        return 2
    print(f"train {len(train)} lines ({sum(r['y'] for r in train)} positive), val {len(val)} "
          f"({sum(r['y'] for r in val)} positive); unlabeled train/val lines: {missing}; extra jobs in train: {n_extra_jobs}; "
          f"features: {','.join(groups)}")

    sweep = []
    C = args.C
    if args.sweep:
        for c in [0.25, 0.5, 1, 2, 4, 8, 16]:
            m, s = grouped_cv(train, groups, c, args.max_features, args.min_df)
            sweep.append({"C": c, "cv_f1_mean": round(m, 4), "cv_f1_std": round(s, 4)})
            print(f"  C={c:<5} grouped 5-fold CV F1 = {m:.3f} ± {s:.3f}")
        C = max(sweep, key=lambda d: d["cv_f1_mean"])["C"]
        print(f"chosen C = {C}")

    cv = None
    if args.cv or args.sweep:
        hit = next((d for d in sweep if d["C"] == C), None)
        m, s_ = (hit["cv_f1_mean"], hit["cv_f1_std"]) if hit else grouped_cv(train, groups, C, args.max_features, args.min_df)
        cv = {"C": C, "cv_f1_mean": round(m, 4), "cv_f1_std": round(s_, 4)}
        print(f"grouped 5-fold CV F1 at C={C}: {m:.3f} ± {s_:.3f}")

    tag = "-".join(g for g in groups if g not in ("text", "heading", "simple")) or "basic"
    fixed = not args.no_fix and args.labels == "llm" and LLM_FIX.exists()
    name = args.name or (f"tfidf-lr-{tag}-C{C}" + (f"-extra{args.extra}" if args.extra else "") + ("-pfix" if fixed else ""))
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(label_fix=fixed, model_version=MODEL_VERSION, feature_groups=groups, C=C, train_lines=len(train), extra_jobs=n_extra_jobs,
                  val_lines=len(val), unlabeled=missing)

    run = None
    if args.wandb:
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "careergraph-line-classifier"),
                         name=name, config=config, job_type="train")

    started = time.time()
    feats, clf = fit(train, groups, C, args.max_features, args.min_df)
    train_seconds = round(time.time() - started, 2)

    Xva, yva = feats.transform(val), np.array([r["y"] for r in val])
    sva = clf.predict_proba(Xva)[:, 1]
    threshold, found = pick_threshold(yva, sva, args.min_recall)
    if not found:
        print(f"note: no threshold reaches val recall >= {args.min_recall}; using 0.5")
    val_metrics = scores(yva, (sva >= threshold).astype(int))
    val_at_05 = scores(yva, (sva >= 0.5).astype(int))
    print(f"val @ threshold {threshold}: {val_metrics}")
    print(f"val @ 0.50:           {val_at_05}")

    names = np.array(feats.names())
    order = np.argsort(clf.coef_[0])
    top_pos = [(n, round(float(w), 3)) for n, w in zip(names[order[::-1][:30]], clf.coef_[0][order[::-1][:30]])]
    top_neg = [(n, round(float(w), 3)) for n, w in zip(names[order[:30]], clf.coef_[0][order[:30]])]

    # Val errors, for error analysis without touching the test set
    val_errors = [{"line_id": r["line_id"], "company": r["company"], "heading": r["section_heading"],
                   "text": r["text"][:200], "llm_label": int(r["y"]), "score": round(float(s), 3)}
                  for r, s in zip(val, sva) if int(s >= threshold) != r["y"]]

    sall = clf.predict_proba(feats.transform(rows))[:, 1]
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r, s in zip(rows, sall):
            f.write(json.dumps({"line_id": r["line_id"], "split": r["split"], "score": round(float(s), 4),
                                "pred": int(s >= threshold), "model": name}) + "\n")
    joblib.dump({"features": feats, "clf": clf, "threshold": threshold, "config": config}, out / "model.joblib")
    metrics = {"name": name, "config": config, "threshold": threshold, "val": val_metrics, "val_at_0.5": val_at_05,
               "sweep": sweep, "cv": cv, "train_seconds": train_seconds,
               "top_positive_features": top_pos, "top_negative_features": top_neg, "val_errors": val_errors}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")

    print("\nstrongest 'keep' features:  " + ", ".join(n for n, _ in top_pos[:15]))
    print("strongest 'drop' features:  " + ", ".join(n for n, _ in top_neg[:15]))
    print(f"val errors: {len(val_errors)} (listed in metrics.json)")
    print(f"\nWrote {out}/model.joblib, predictions.jsonl, metrics.json")

    if run:
        import wandb
        for d in sweep:
            run.log({"sweep/C": d["C"], "sweep/cv_f1_mean": d["cv_f1_mean"], "sweep/cv_f1_std": d["cv_f1_std"]})
        if cv:
            run.summary.update({"cv/f1_mean": cv["cv_f1_mean"], "cv/f1_std": cv["cv_f1_std"]})
        run.summary.update({"val/precision": val_metrics["precision"], "val/recall": val_metrics["recall"],
                            "val/f1": val_metrics["f1"], "threshold": threshold, "C": C,
                            "train_seconds": train_seconds, "train_lines": len(train)})
        run.log({"top_features": wandb.Table(columns=["direction", "feature", "weight"],
                                             data=[["keep", n, w] for n, w in top_pos] + [["drop", n, w] for n, w in top_neg]),
                 "val_errors": wandb.Table(columns=list(val_errors[0]) if val_errors else ["none"],
                                           data=[list(e.values()) for e in val_errors] or [["-"]])})
        art = wandb.Artifact(name.replace(".", "_"), type="model", metadata={"threshold": threshold, **config})
        art.add_file(str(out / "model.joblib"))
        run.log_artifact(art)
        run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
