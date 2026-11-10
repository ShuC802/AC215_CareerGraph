"""Model 2: frozen open-source sentence embeddings + logistic regression.

Same task, data, labels and protocol as train.py (TF-IDF + LR), so the two are directly comparable:
    same lines, splits and LLM labels (train split + --extra N extra jobs, preferred-section fix unless --no-fix)
    same three input groups: the line text, its section heading, and the six simple features
    same model selection: C by grouped 5-fold CV on train (--sweep); threshold on val
    (best precision with val recall >= --min-recall); the human test set is never used here
    same outputs: out/line-classifier/<name>/{model.joblib, predictions.jsonl, metrics.json}, read by evaluate.py

Only the text representation changes: instead of TF-IDF, the line and the heading are each encoded by a local
sentence-embedding model (default BAAI/bge-small-en-v1.5, 384 dims, runs on CPU; downloaded once from Hugging Face).
The encoder is frozen (not trained). Embeddings are cached in out/line-classifier/_embeddings/, so later runs
(other C values, --no-fix, learning curves) do not re-encode.

Variants (chosen by grouped CV on train only, never by test):
    --input separate   line and heading encoded separately, then concatenated (default, mirrors TF-IDF)
    --input joint      one sentence "heading: line", so the encoder sees the line in its section
    --head lr          logistic regression (balanced class weights), C swept   (default)
    --head mlp         one hidden layer (256, ReLU), L2 alpha swept; positives repeated to balance classes

Run from the repository root (the "nn" extra installs sentence-transformers and torch):
    uv run --project src/line-classifier --extra nn python src/line-classifier/train_embed.py --extra 300 --sweep
    uv run --project src/line-classifier --extra nn python src/line-classifier/train_embed.py --extra 300 --sweep --input joint --head mlp
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import LLM_FIX, ROOT, load_rows, scores  # noqa: E402  (identical data loading and metrics)

MODEL_VERSION = "line-clf-embed-lr-v1"
DEFAULT_ENCODER = "BAAI/bge-small-en-v1.5"
C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1, 0.3, 1.0]        # LR inverse regularization
ALPHA_GRID = [0.001, 0.01, 0.1]                          # MLP L2 penalty
SIMPLE_NAMES = ["is_heading", "had_bullet", "ends_with_colon", "has_digit", "log_words", "fragment"]


def simple_features(r: dict) -> list[float]:
    """The same six simple features as train.py's 'simple' group."""
    letters = len(re.findall(r"[A-Za-z]", r["text"]))
    return [float(r["is_heading"]), float(r["had_bullet"]), float(r["ends_with_colon"]),
            float(r["has_digit"]), float(np.log1p(r["n_words"])), float(r["n_words"] <= 2 or letters < 4)]


class Encoder:
    """Encode texts with a sentence-transformers model, caching vectors by text hash on disk."""

    def __init__(self, name: str, cache_dir: Path, batch_size: int = 64):
        self.name, self.batch_size = name, batch_size
        self.path = cache_dir / (re.sub(r"[^A-Za-z0-9_.-]", "_", name) + ".npz")
        self.cache: dict[str, np.ndarray] = {}
        if self.path.exists():
            data = np.load(self.path)
            self.cache = dict(zip(data["keys"].tolist(), data["vecs"]))
        self.model = None

    @staticmethod
    def key(text: str) -> str:
        return hashlib.sha1(text.encode("utf-8")).hexdigest()

    def _encode(self, texts: list[str]) -> np.ndarray:
        if self.name.startswith("hash:"):          # offline smoke test: random projection of hashed words
            dim = int(self.name.split(":")[1])
            out = np.zeros((len(texts), dim), dtype=np.float32)
            for i, t in enumerate(texts):
                for w in re.findall(r"\w+", t.lower()):
                    h = int(hashlib.md5(w.encode()).hexdigest(), 16)
                    out[i, h % dim] += 1.0 if (h >> 64) % 2 else -1.0
            return out / np.maximum(np.linalg.norm(out, axis=1, keepdims=True), 1e-9)
        if self.model is None:
            from sentence_transformers import SentenceTransformer
            self.model = SentenceTransformer(self.name, device="cpu")
        return self.model.encode(texts, batch_size=self.batch_size, normalize_embeddings=True,
                                 show_progress_bar=True, convert_to_numpy=True).astype(np.float32)

    def __call__(self, texts: list[str]) -> np.ndarray:
        todo = sorted({t for t in texts if self.key(t) not in self.cache})
        if todo:
            print(f"encoding {len(todo)} new texts with {self.name} ...", flush=True)
            started = time.time()
            for t, v in zip(todo, self._encode(todo)):
                self.cache[self.key(t)] = v
            print(f"  done in {time.time() - started:.0f}s", flush=True)
            self.path.parent.mkdir(parents=True, exist_ok=True)
            keys = list(self.cache)
            np.savez(self.path, keys=np.array(keys), vecs=np.stack([self.cache[k] for k in keys]))
        return np.stack([self.cache[self.key(t)] for t in texts])


def joint_text(r: dict) -> str:
    heading = (r["section_heading"] or "").strip().rstrip(":：").strip()
    return f"{heading}: {r['text']}" if heading and not r["is_heading"] else r["text"]


def matrix(rows: list[dict], enc: Encoder, mode: str = "separate") -> np.ndarray:
    """Text, heading and the six simple features: the same three groups as TF-IDF text,heading,simple.
    separate: [line embedding | heading embedding | simple]; joint: [embedding of "heading: line" | simple]."""
    simple = np.array([simple_features(r) for r in rows], dtype=np.float32)
    if mode == "joint":
        return np.hstack([enc([joint_text(r) for r in rows]), simple])
    line = enc([r["text"] for r in rows])
    head = enc([r["section_heading"] or "(none)" for r in rows])
    return np.hstack([line, head, simple])


def fit(X: np.ndarray, y: np.ndarray, param: float, head: str = "lr"):
    """param = C for LR, alpha for the MLP."""
    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    if head == "mlp":
        # MLPClassifier has no class weights: repeat positive rows to roughly balance the classes (like 'balanced')
        k = max(1, int(round((y == 0).sum() / max(1, (y == 1).sum()))))
        idx = np.concatenate([np.arange(len(y))] + [np.where(y == 1)[0]] * (k - 1))
        clf = MLPClassifier(hidden_layer_sizes=(256,), alpha=param, early_stopping=True, validation_fraction=0.1,
                            n_iter_no_change=5, max_iter=200, random_state=0)
        clf.fit(Xs[idx], y[idx])
    else:
        clf = LogisticRegression(C=param, class_weight="balanced", max_iter=5000)
        clf.fit(Xs, y)
    return scaler, clf


def grouped_cv(X, y, jobs, param, head="lr", folds=5):
    """F1 at threshold 0.5, 5 folds grouped by job; same folds as train.py (GroupKFold on the same rows)."""
    f1s = []
    for tr, te in GroupKFold(n_splits=folds).split(X, groups=jobs):
        scaler, clf = fit(X[tr], y[tr], param, head)
        f1s.append(f1_score(y[te], clf.predict(scaler.transform(X[te])), zero_division=0))
    return float(np.mean(f1s)), float(np.std(f1s))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--encoder", default=DEFAULT_ENCODER, help="sentence-transformers model name ('hash:256' = offline test)")
    ap.add_argument("--extra", type=int, default=0, help="add N LLM-labeled extra jobs to training (as in train.py)")
    ap.add_argument("--guide", default="line-guide-v2")
    ap.add_argument("--no-fix", action="store_true", help="ignore labels_llm_fix.jsonl (preferred-section relabels)")
    ap.add_argument("--input", choices=["separate", "joint"], default="separate")
    ap.add_argument("--head", choices=["lr", "mlp"], default="lr")
    ap.add_argument("--C", type=float, default=None, help="LR: C (default 0.01); MLP: alpha (default 0.01)")
    ap.add_argument("--sweep", action="store_true", help=f"choose C {C_GRID} (LR) or alpha {ALPHA_GRID} (MLP) by grouped 5-fold CV")
    ap.add_argument("--grid", default=None, help="comma list replacing the default sweep grid, e.g. 0.1,0.3,1,3")
    ap.add_argument("--cv", action="store_true", help="also report grouped 5-fold CV F1 at the final C")
    ap.add_argument("--min-recall", type=float, default=0.85)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "out/line-classifier")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    rows = load_rows("llm", args.guide, args.extra, fix=not args.no_fix)
    train = [r for r in rows if r["split"] == "train" and r["y"] is not None]
    val = [r for r in rows if r["split"] == "val" and r["y"] is not None]
    n_extra_jobs = len({r["job_id"] for r in train if r["job_id"].startswith(("x:", "x2:"))})
    print(f"train {len(train)} lines ({sum(r['y'] for r in train)} positive), val {len(val)} "
          f"({sum(r['y'] for r in val)} positive); extra jobs in train: {n_extra_jobs}; encoder: {args.encoder}")

    enc = Encoder(args.encoder, args.out / "_embeddings", args.batch_size)
    started = time.time()
    X_all = matrix(rows, enc, args.input)                 # every split is encoded once (no labels involved), then cached
    encode_seconds = round(time.time() - started, 1)
    index = {r["line_id"]: i for i, r in enumerate(rows)}
    Xtr = X_all[[index[r["line_id"]] for r in train]]
    ytr = np.array([r["y"] for r in train])
    jobs = np.array([r["job_id"] for r in train])
    Xva = X_all[[index[r["line_id"]] for r in val]]
    yva = np.array([r["y"] for r in val])

    grid = ([float(x) for x in args.grid.split(",")] if args.grid
            else ALPHA_GRID if args.head == "mlp" else C_GRID)
    sweep, C = [], (args.C if args.C is not None else 0.01)
    if args.sweep:
        for c in grid:
            m, s = grouped_cv(Xtr, ytr, jobs, c, args.head)
            sweep.append({"C": c, "cv_f1_mean": round(m, 4), "cv_f1_std": round(s, 4)})
            print(f"  {'alpha' if args.head == 'mlp' else 'C'}={c:<6} grouped 5-fold CV F1 = {m:.3f} ± {s:.3f}", flush=True)
        C = max(sweep, key=lambda d: d["cv_f1_mean"])["C"]
        print(f"chosen {'alpha' if args.head == 'mlp' else 'C'} = {C}"
              + ("  (edge of the grid: consider a wider range)" if C in (grid[0], grid[-1]) else ""))
    cv = None
    if args.cv or args.sweep:
        hit = next((d for d in sweep if d["C"] == C), None)
        m, s = (hit["cv_f1_mean"], hit["cv_f1_std"]) if hit else grouped_cv(Xtr, ytr, jobs, C, args.head)
        cv = {"C": C, "cv_f1_mean": round(m, 4), "cv_f1_std": round(s, 4)}
        print(f"grouped 5-fold CV F1 at {'alpha' if args.head == 'mlp' else 'C'}={C}: {m:.3f} ± {s:.3f}")

    fixed = not args.no_fix and LLM_FIX.exists()
    short = args.encoder.split("/")[-1].replace(":", "")
    param = ("a" if args.head == "mlp" else "C") + str(C)
    name = args.name or (f"embed-{args.head}-{args.input}-{short}-{param}" + (f"-extra{args.extra}" if args.extra else "") + ("-pfix" if fixed else ""))
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(label_fix=fixed, model_version=MODEL_VERSION, feature_groups=["text", "heading", "simple"], C=C,
                  head=args.head, input=args.input,
                  train_lines=len(train), extra_jobs=n_extra_jobs, val_lines=len(val), dims=int(X_all.shape[1]))

    started = time.time()
    scaler, clf = fit(Xtr, ytr, C, args.head)
    train_seconds = round(time.time() - started, 2)

    sva = clf.predict_proba(scaler.transform(Xva))[:, 1]
    best = (0.5, -1.0)
    for t in np.arange(0.05, 0.96, 0.01):     # identical threshold rule to train.py
        p = (sva >= t).astype(int)
        r, pr = recall_score(yva, p, zero_division=0), precision_score(yva, p, zero_division=0)
        if r >= args.min_recall and pr > best[1]:
            best = (round(float(t), 2), pr)
    threshold = best[0]
    val_metrics = scores(yva, (sva >= threshold).astype(int))
    val_at_05 = scores(yva, (sva >= 0.5).astype(int))
    print(f"val @ threshold {threshold}: {val_metrics}")
    print(f"val @ 0.50:           {val_at_05}")

    val_errors = [{"line_id": r["line_id"], "company": r["company"], "heading": r["section_heading"],
                   "text": r["text"][:200], "llm_label": int(r["y"]), "score": round(float(s), 3)}
                  for r, s in zip(val, sva) if int(s >= threshold) != r["y"]]
    sall = clf.predict_proba(scaler.transform(X_all))[:, 1]
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r, s in zip(rows, sall):
            f.write(json.dumps({"line_id": r["line_id"], "split": r["split"], "score": round(float(s), 4),
                                "pred": int(s >= threshold), "model": name}) + "\n")
    joblib.dump({"encoder": args.encoder, "input": args.input, "head": args.head, "scaler": scaler, "clf": clf, "threshold": threshold, "config": config},
                out / "model.joblib")
    simple_weights = (dict(zip(SIMPLE_NAMES, [round(float(w), 3) for w in clf.coef_[0][-6:]]))
                      if args.head == "lr" else {})
    metrics = {"name": name, "config": config, "threshold": threshold, "val": val_metrics, "val_at_0.5": val_at_05,
               "sweep": sweep, "cv": cv, "encode_seconds": encode_seconds, "train_seconds": train_seconds,
               "simple_feature_weights": simple_weights, "val_errors": val_errors}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    if simple_weights:
        print(f"simple-feature weights (standardized): {simple_weights}")
    print(f"val errors: {len(val_errors)} (listed in metrics.json)")
    print(f"\nWrote {out}/model.joblib, predictions.jsonl, metrics.json")

    if args.wandb:
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "careergraph-line-classifier"),
                         name=name, config=config, job_type="train")
        for d in sweep:
            run.log({"sweep/C": d["C"], "sweep/cv_f1_mean": d["cv_f1_mean"], "sweep/cv_f1_std": d["cv_f1_std"]})
        if cv:
            run.summary.update({"cv/f1_mean": cv["cv_f1_mean"], "cv/f1_std": cv["cv_f1_std"]})
        run.summary.update({"val/precision": val_metrics["precision"], "val/recall": val_metrics["recall"],
                            "val/f1": val_metrics["f1"], "threshold": threshold, "C": C})
        art = wandb.Artifact(name.replace(".", "_"), type="model", metadata={"threshold": threshold, **config})
        art.add_file(str(out / "model.joblib"))
        run.log_artifact(art)
        run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
