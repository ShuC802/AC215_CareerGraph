"""Model 3: fine-tune a pre-trained transformer (default BAAI/bge-small-en-v1.5, the same encoder model 2 uses frozen).

Same task, data, labels and outputs as train.py and train_embed.py:
    same lines, splits and LLM labels (train split + --extra N extra jobs, preferred-section fix unless --no-fix)
    same three inputs: the section heading and the line, given to the encoder as one sentence pair
    ("[CLS] heading [SEP] line [SEP]"), plus the six simple features appended to the [CLS] vector
    same class balancing (positive loss weight = negatives / positives)
    same threshold rule on val (best precision with val recall >= --min-recall); the human test set is never used here
    same outputs: out/line-classifier/<name>/{predictions.jsonl, metrics.json, model.pt}, read by evaluate.py

Training: AdamW (lr --lr, weight decay 0.01), linear warm-up (10% of steps) then linear decay, gradient clipping 1.0,
dropout 0.1 before the classification layer. After every epoch, F1 on val is computed; the epoch with the best val F1
is kept (early stopping by val). Standard fine-tuning settings are used instead of a CV sweep (one CPU run takes
tens of minutes); --cv reports grouped 5-fold CV F1 at a fixed number of epochs, for comparison with models 1 and 2.

Run from the repository root (the "nn" extra installs torch and transformers; a GPU is used automatically if present):
    uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --limit 300 --epochs 1   # smoke test
    uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --seed 1
    uv run --project src/line-classifier --extra nn python src/line-classifier/train_transformer.py --extra 300 --cv --epochs 2
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import LLM_FIX, ROOT, load_rows, pick_threshold, scores  # noqa: E402  (identical data loading and metrics)
from train_embed import SIMPLE_NAMES, simple_features  # noqa: E402  (identical simple features)

MODEL_VERSION = "line-clf-finetune-v1"
DEFAULT_BASE = "BAAI/bge-small-en-v1.5"


def set_seed(seed: int) -> None:
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def build_model(base: str, n_simple: int, dropout: float = 0.1):
    import torch
    from transformers import AutoModel

    class LineClassifier(torch.nn.Module):
        """Encoder -> [CLS] vector, concatenated with the simple features -> dropout -> one logit."""

        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(base)
            self.dropout = torch.nn.Dropout(dropout)
            self.head = torch.nn.Linear(self.encoder.config.hidden_size + n_simple, 1)

        def forward(self, input_ids, attention_mask, simple, token_type_ids=None):
            kwargs = {"input_ids": input_ids, "attention_mask": attention_mask}
            if token_type_ids is not None:
                kwargs["token_type_ids"] = token_type_ids
            cls = self.encoder(**kwargs).last_hidden_state[:, 0]
            return self.head(self.dropout(torch.cat([cls, simple], dim=1))).squeeze(-1)

    return LineClassifier()


class Data:
    """Tokenized sentence pairs (heading, line) and standardized simple features."""

    def __init__(self, tokenizer, max_len: int, mean: np.ndarray, std: np.ndarray):
        self.tok, self.max_len, self.mean, self.std = tokenizer, max_len, mean, std

    def simple(self, rows):
        return ((np.array([simple_features(r) for r in rows], dtype=np.float32) - self.mean) / self.std).astype(np.float32)

    def batches(self, rows, batch_size: int, shuffle: bool, rng: random.Random | None = None, with_labels: bool = True):
        import torch
        # Length bucketing (speed only): batches hold lines of similar length, so little padding is computed.
        # Training: shuffle, sort within windows of 50 batches, then shuffle the batch order. Scoring: sort by length.
        length = lambda i: len(rows[i]["text"]) + len(rows[i]["section_heading"] or "")  # noqa: E731
        order = list(range(len(rows)))
        if shuffle:
            rng.shuffle(order)
            window = batch_size * 50
            order = [i for w in range(0, len(order), window) for i in sorted(order[w:w + window], key=length)]
            groups = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
            rng.shuffle(groups)
        else:
            order.sort(key=length)
            groups = [order[s:s + batch_size] for s in range(0, len(order), batch_size)]
        for idx in groups:
            batch = [rows[i] for i in idx]
            enc = self.tok([r["section_heading"] or "(none)" for r in batch], [r["text"] for r in batch],
                           truncation="longest_first", max_length=self.max_len, padding=True, return_tensors="pt")
            enc["simple"] = torch.from_numpy(self.simple(batch))
            if with_labels:
                enc["labels"] = torch.tensor([float(r["y"]) for r in batch])
            yield idx, enc


def predict(model, data: Data, rows, batch_size: int, device) -> np.ndarray:
    """Probabilities for rows; identical (heading, line, features) inputs are scored once."""
    import torch
    keys = [(r["section_heading"] or "", r["text"], tuple(simple_features(r))) for r in rows]
    first: dict = {}
    for i, k in enumerate(keys):
        first.setdefault(k, i)
    unique = list(first.values())
    urows = [rows[i] for i in unique]
    out = np.zeros(len(urows), dtype=np.float32)
    model.eval()
    with torch.no_grad():
        for idx, enc in data.batches(urows, batch_size * 2, shuffle=False, with_labels=False):
            enc = {k: v.to(device) for k, v in enc.items()}
            out[idx] = torch.sigmoid(model(**enc)).float().cpu().numpy()
    pos = {i: n for n, i in enumerate(unique)}
    return np.array([out[pos[first[k]]] for k in keys])


def train_once(train_rows, val_rows, args, device, log=print, on_epoch=None):
    """Fine-tune on train_rows; if val_rows is given, keep the epoch with the best val F1 (threshold 0.5)."""
    import torch
    from transformers import AutoTokenizer, get_linear_schedule_with_warmup

    set_seed(args.seed)
    tok = AutoTokenizer.from_pretrained(args.base)
    feats = np.array([simple_features(r) for r in train_rows], dtype=np.float32)
    mean, std = feats.mean(0), feats.std(0) + 1e-6
    data = Data(tok, args.max_len, mean, std)
    model = build_model(args.base, len(SIMPLE_NAMES)).to(device)

    y = np.array([r["y"] for r in train_rows])
    pos_weight = torch.tensor(float((y == 0).sum()) / max(1, (y == 1).sum()), device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    no_decay = ("bias", "LayerNorm.weight")
    params = [{"params": [p for n, p in model.named_parameters() if not any(k in n for k in no_decay)], "weight_decay": 0.01},
              {"params": [p for n, p in model.named_parameters() if any(k in n for k in no_decay)], "weight_decay": 0.0}]
    opt = torch.optim.AdamW(params, lr=args.lr)
    steps_per_epoch = (len(train_rows) + args.batch_size - 1) // args.batch_size
    total = steps_per_epoch * args.epochs
    sched = get_linear_schedule_with_warmup(opt, int(0.1 * total), total)
    rng = random.Random(args.seed)

    history, best = [], {"epoch": 0, "val_f1": -1.0, "state": None}
    started = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        running, n = 0.0, 0
        for step, (_, enc) in enumerate(data.batches(train_rows, args.batch_size, shuffle=True, rng=rng), 1):
            enc = {k: v.to(device) for k, v in enc.items()}
            labels = enc.pop("labels")
            loss = loss_fn(model(**enc), labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            running, n = running + loss.item(), n + 1
            if step == 30 and epoch == 1:
                per_step = (time.time() - started) / 30
                log(f"  ~{per_step:.2f}s per step; about {per_step * total / 60:.0f} min for {args.epochs} epoch(s) "
                    f"of {steps_per_epoch} steps (plus scoring)")
            if step % 100 == 0:
                log(f"  epoch {epoch} step {step}/{steps_per_epoch}  mean loss {running / n:.4f}")
        entry = {"epoch": epoch, "train_loss": round(running / max(1, n), 4),
                 "minutes": round((time.time() - started) / 60, 1)}
        if val_rows:
            p = predict(model, data, val_rows, args.batch_size, device)
            yv = np.array([r["y"] for r in val_rows])
            entry["val_f1@0.5"] = round(f1_score(yv, (p >= 0.5).astype(int), zero_division=0), 4)
            if entry["val_f1@0.5"] > best["val_f1"]:
                best = {"epoch": epoch, "val_f1": entry["val_f1@0.5"],
                        "state": {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}}
        history.append(entry)
        if on_epoch:
            on_epoch(entry)
        log(f"epoch {epoch}: {entry}")
    if best["state"] is not None:
        model.load_state_dict(best["state"])
    return model, data, history, best["epoch"] or args.epochs, (mean, std)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--base", default=DEFAULT_BASE, help="Hugging Face model to fine-tune")
    ap.add_argument("--extra", type=int, default=0, help="add N LLM-labeled extra jobs to training (as in train.py)")
    ap.add_argument("--guide", default="line-guide-v2")
    ap.add_argument("--no-fix", action="store_true", help="ignore labels_llm_fix.jsonl (preferred-section relabels)")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=3e-5)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--max-len", type=int, default=128, help="max tokens for heading + line")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--min-recall", type=float, default=0.85)
    ap.add_argument("--cv", action="store_true", help="instead of the normal run: grouped 5-fold CV F1 at --epochs")
    ap.add_argument("--limit", type=int, default=0, help="smoke test: use only the first N train and N val lines")
    ap.add_argument("--threads", type=int, default=0, help="CPU threads for torch (0 = torch default)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--out", type=Path, default=ROOT / "out/line-classifier")
    ap.add_argument("--wandb", action="store_true")
    args = ap.parse_args()

    import torch
    if args.threads:
        torch.set_num_threads(args.threads)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    rows = load_rows("llm", args.guide, args.extra, fix=not args.no_fix)
    train = [r for r in rows if r["split"] == "train" and r["y"] is not None]
    val = [r for r in rows if r["split"] == "val" and r["y"] is not None]
    if args.limit:
        train, val = train[:args.limit], val[:args.limit]
    n_extra_jobs = len({r["job_id"] for r in train if r["job_id"].startswith(("x:", "x2:"))})
    print(f"train {len(train)} lines ({sum(r['y'] for r in train)} positive), val {len(val)} "
          f"({sum(r['y'] for r in val)} positive); extra jobs in train: {n_extra_jobs}; base: {args.base}; "
          f"device: {device}; threads: {torch.get_num_threads()}")

    fixed = not args.no_fix and LLM_FIX.exists()
    short = args.base.split("/")[-1]
    base_name = (f"finetune-{short}-lr{args.lr:g}-e{args.epochs}-s{args.seed}" + (f"-extra{args.extra}" if args.extra else "")
                 + ("-pfix" if fixed else "") + ("-smoke" if args.limit else ""))
    config = {k: (str(v) if isinstance(v, Path) else v) for k, v in vars(args).items()}
    config.update(label_fix=fixed, model_version=MODEL_VERSION, inputs=["heading [SEP] line", "simple"],
                  train_lines=len(train), extra_jobs=n_extra_jobs, val_lines=len(val), device=str(device))

    if args.cv:   # grouped 5-fold CV at a fixed number of epochs, F1 at 0.5 (as models 1 and 2 report)
        jobs = np.array([r["job_id"] for r in train])
        f1s = []
        for k, (tr, te) in enumerate(GroupKFold(n_splits=5).split(train, groups=jobs), 1):
            print(f"fold {k}/5: train {len(tr)}, held out {len(te)}", flush=True)
            model, data, _, _, _ = train_once([train[i] for i in tr], None, args, device)
            held = [train[i] for i in te]
            p = predict(model, data, held, args.batch_size, device)
            f1s.append(f1_score([r["y"] for r in held], (p >= 0.5).astype(int), zero_division=0))
            print(f"fold {k}: F1 {f1s[-1]:.4f}", flush=True)
        cv = {"epochs": args.epochs, "fold_f1": [round(x, 4) for x in f1s],
              "cv_f1_mean": round(float(np.mean(f1s)), 4), "cv_f1_std": round(float(np.std(f1s)), 4)}
        out = args.out / (args.name or base_name + "-cv")
        out.mkdir(parents=True, exist_ok=True)
        (out / "cv.json").write_text(json.dumps({"config": config, "cv": cv}, indent=2), encoding="utf-8")
        print(f"grouped 5-fold CV F1 at {args.epochs} epoch(s): {cv['cv_f1_mean']:.3f} ± {cv['cv_f1_std']:.3f}")
        print(f"Wrote {out / 'cv.json'}")
        return 0

    run = None
    if args.wandb:   # started before training, so the per-epoch curves appear live in W&B
        import wandb
        run = wandb.init(project=os.environ.get("WANDB_PROJECT", "careergraph-line-classifier"),
                         name=args.name or base_name, config=config, job_type="train")
    started = time.time()
    model, data, history, best_epoch, (mean, std) = train_once(
        train, val, args, device, on_epoch=(lambda e: run.log(e, step=e["epoch"])) if run else None)
    train_minutes = round((time.time() - started) / 60, 1)
    print(f"best epoch by val F1: {best_epoch}")

    sva = predict(model, data, val, args.batch_size, device)
    yva = np.array([r["y"] for r in val])
    threshold, found = pick_threshold(yva, sva, args.min_recall)
    if not found:
        print(f"note: no threshold reaches val recall >= {args.min_recall}; using 0.5")
    val_metrics = scores(yva, (sva >= threshold).astype(int))
    val_at_05 = scores(yva, (sva >= 0.5).astype(int))
    print(f"val @ threshold {threshold}: {val_metrics}")
    print(f"val @ 0.50:           {val_at_05}")

    name = args.name or base_name
    out = args.out / name
    out.mkdir(parents=True, exist_ok=True)
    pred_rows = rows if not args.limit else train + val
    print(f"scoring {len(pred_rows)} lines (all splits) ...", flush=True)
    sall = predict(model, data, pred_rows, args.batch_size, device)
    with open(out / "predictions.jsonl", "w", encoding="utf-8") as f:
        for r, s in zip(pred_rows, sall):
            f.write(json.dumps({"line_id": r["line_id"], "split": r["split"], "score": round(float(s), 4),
                                "pred": int(s >= threshold), "model": name}) + "\n")
    torch.save({"state_dict": model.state_dict(), "base": args.base, "max_len": args.max_len,
                "simple_mean": mean.tolist(), "simple_std": std.tolist(), "threshold": threshold, "config": config},
               out / "model.pt")
    val_errors = [{"line_id": r["line_id"], "company": r["company"], "heading": r["section_heading"],
                   "text": r["text"][:200], "llm_label": int(r["y"]), "score": round(float(s), 3)}
                  for r, s in zip(val, sva) if int(s >= threshold) != r["y"]]
    metrics = {"name": name, "config": config, "threshold": threshold, "best_epoch": best_epoch, "history": history,
               "val": val_metrics, "val_at_0.5": val_at_05, "train_minutes": train_minutes, "val_errors": val_errors}
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"val errors: {len(val_errors)} (listed in metrics.json); training took {train_minutes} min")
    print(f"\nWrote {out}/model.pt, predictions.jsonl, metrics.json")

    if run:
        run.summary.update({"val/precision": val_metrics["precision"], "val/recall": val_metrics["recall"],
                            "val/f1": val_metrics["f1"], "val/f1_at_0.5": val_at_05["f1"], "threshold": threshold,
                            "best_epoch": best_epoch, "train_minutes": train_minutes})
        run.save(str(out / "metrics.json"), base_path=str(out))
        run.finish()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
