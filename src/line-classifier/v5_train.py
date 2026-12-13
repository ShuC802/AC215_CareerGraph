"""Train the v5 line classifier: the Colab notebook Retrain_3_Labels (cell 4) as a function.

Model: base encoder (BAAI/bge-small-en-v1.5) on the pair (heading path, line), CLS vector plus the
6 line features -> linear layer -> 3 sigmoid outputs (G, S, I). Weighted BCE, AdamW, linear warmup.
One model per seed; per seed, the epoch kept is the one with the smallest middle band among epochs
whose mean val F1 is within 0.02 of that seed's best. Scores are the mean of the seeds.

The heading path and the 6 features come from the serving code (cg_v5.hd, select_v5.simple_features),
so training and serving cannot drift apart. Checkpoints have the keys select_v5.load_models reads.
"""

from __future__ import annotations

import random
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src" / "jd-parser"))

import cg_v5  # noqa: E402
import select_v5  # noqa: E402
from v5_data import KINDS, split_rows, targets  # noqa: E402
from v5_eval import middle_size  # noqa: E402

DEFAULTS = dict(base_model="BAAI/bge-small-en-v1.5", epochs=8, lr=3e-5, batch=32, max_len=128,
                seeds=(1, 2, 3), weight_decay=0.01, warmup=0.1, dropout=0.1, pick_margin=0.02)


def checkpoint_name(seed: int) -> str:
    return f"model3label_v5_s{seed}.pt"


def train(rows, label, out: Path, log=print, on_epoch=None, **overrides) -> dict:
    """Train all seeds, write checkpoints to `out`, return {"history", "picked", "preds"}.

    on_epoch(seed, record) is called after every epoch (for MLflow). preds: one dict per val/test line.
    """
    import torch
    from sklearn.metrics import f1_score
    from transformers import AutoModel, AutoTokenizer, get_linear_schedule_with_warmup

    cfg = {**DEFAULTS, **overrides}
    device = "cuda" if torch.cuda.is_available() else "cpu"
    log(f"device {device}" + ("" if device == "cuda" else " (CPU: smoke runs only)"))
    use_amp = device == "cuda"
    data = [dict(r, y=targets(label[r["line_id"]])) for r in rows]
    part = split_rows(data)
    F = np.array([select_v5.simple_features(r) for r in part["train"]], dtype=np.float32)
    mean, std = F.mean(0), F.std(0) + 1e-6
    tok = AutoTokenizer.from_pretrained(cfg["base_model"])

    class Net(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(cfg["base_model"])
            self.dropout = torch.nn.Dropout(cfg["dropout"])
            self.head = torch.nn.Linear(self.encoder.config.hidden_size + 6, len(KINDS))

        def forward(self, simple, **enc):
            return self.head(self.dropout(torch.cat([self.encoder(**enc).last_hidden_state[:, 0], simple], 1)))

    def batch(rs):
        enc = tok([cg_v5.hd(r) for r in rs], [r["text"] for r in rs], truncation="longest_first",
                  max_length=cfg["max_len"], padding=True, return_tensors="pt")
        feats = (np.array([select_v5.simple_features(r) for r in rs], dtype=np.float32) - mean) / std
        enc["simple"] = torch.from_numpy(feats.astype(np.float32))
        return {k: v.to(device) for k, v in enc.items()}

    def predict(net, rs):
        net.eval()
        order = sorted(range(len(rs)), key=lambda i: len(rs[i]["text"]))
        out = np.zeros((len(rs), len(KINDS)))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            for i in range(0, len(order), 128):
                idx = order[i:i + 128]
                out[idx] = torch.sigmoid(net(**batch([rs[k] for k in idx])).float()).cpu().numpy()
        return out

    Y = np.array([r["y"] for r in part["train"]])
    Yv = np.array([r["y"] for r in part["val"]])
    log(f"train {len(part['train'])} lines, positives " + str(dict(zip(KINDS, Y.sum(0).astype(int).tolist()))))
    weight = torch.tensor((1 - Y).sum(0) / np.maximum(1, Y.sum(0)), dtype=torch.float32, device=device)
    loss_fn = torch.nn.BCEWithLogitsLoss(pos_weight=weight)

    def decay(n):
        return 0.0 if "bias" in n or "LayerNorm.weight" in n else cfg["weight_decay"]

    out.mkdir(parents=True, exist_ok=True)
    history, picked, pv_all, pt_all = [], {}, {}, {}
    for seed in cfg["seeds"]:
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        net = Net().to(device)
        opt = torch.optim.AdamW([dict(params=[p], weight_decay=decay(n)) for n, p in net.named_parameters()], lr=cfg["lr"])
        steps = (len(part["train"]) + cfg["batch"] - 1) // cfg["batch"] * cfg["epochs"]
        sched = get_linear_schedule_with_warmup(opt, int(cfg["warmup"] * steps), steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
        hist, states = [], []
        for epoch in range(1, cfg["epochs"] + 1):
            net.train()
            order = list(range(len(part["train"])))
            random.shuffle(order)
            total, t0 = 0.0, time.time()
            for i in range(0, len(order), cfg["batch"]):
                rs = [part["train"][k] for k in order[i:i + cfg["batch"]]]
                with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
                    loss = loss_fn(net(**batch(rs)).float(), torch.tensor([r["y"] for r in rs], device=device))
                opt.zero_grad()
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
                scaler.step(opt)
                scaler.update()
                sched.step()
                total += loss.item()
            pv = predict(net, part["val"])
            f1 = [float(f1_score(Yv[:, k], pv[:, k] >= .5, zero_division=0)) for k in range(len(KINDS))]
            mid, low = middle_size(pv, Yv)
            rec = dict(seed=seed, epoch=epoch, loss=total / (len(order) / cfg["batch"]), val_f1=dict(zip(KINDS, f1)),
                       middle=mid, low=low, seconds=time.time() - t0)
            hist.append(rec)
            states.append({k: v.detach().cpu().clone() for k, v in net.state_dict().items()})
            log(f"seed {seed} epoch {epoch} loss {rec['loss']:.3f} val F1 G {f1[0]:.3f} S {f1[1]:.3f} I {f1[2]:.3f} "
                f"middle {mid} (low {low:.3f}) {rec['seconds']:.0f}s")
            if on_epoch:
                on_epoch(seed, rec)
        top = max(np.mean(list(h["val_f1"].values())) for h in hist)
        pick = min((h for h in hist if np.mean(list(h["val_f1"].values())) >= top - cfg["pick_margin"]), key=lambda h: h["middle"])
        state = states[pick["epoch"] - 1]
        torch.save(dict(state_dict=state, base=cfg["base_model"], max_len=cfg["max_len"], simple_mean=mean.tolist(),
                        simple_std=std.tolist(), kinds=KINDS, seed=seed, epoch=pick["epoch"]), out / checkpoint_name(seed))
        net.load_state_dict(state)
        pv_all[seed], pt_all[seed] = predict(net, part["val"]), predict(net, part["test"])
        picked[seed] = pick["epoch"]
        history += hist
        log(f"seed {seed}: kept epoch {pick['epoch']} (middle {pick['middle']})")
        del states, net, opt

    preds = []
    for s, by_seed in (("val", pv_all), ("test", pt_all)):
        avg = np.mean([by_seed[seed] for seed in cfg["seeds"]], 0)
        for n, r in enumerate(part[s]):
            preds.append(dict(line_id=r["line_id"], split=s, **{k: round(float(x), 6) for k, x in zip(KINDS, avg[n])},
                              by_seed={str(seed): [round(float(x), 6) for x in by_seed[seed][n]] for seed in cfg["seeds"]}))
    return {"history": history, "picked": picked, "preds": preds, "config": {**cfg, "seeds": list(cfg["seeds"])}, "device": device}
