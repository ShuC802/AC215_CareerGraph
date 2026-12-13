"""Score v5 classifier predictions the same way as the Colab notebook (Retrain_3_Labels cell 5).

Input: one prediction per val/test line {"line_id", "split", "G", "S", "I", "by_seed": {seed: [G, S, I]}}.
Thresholds are chosen on val (MS4 rule: highest precision with recall >= 0.85, else 0.5) and
applied to test; the 95% interval resamples whole JDs. "any" means the max of the three scores.

Online the classifier only routes lines: >= 0.9 kept, < 0.01 dropped, the rest go to the LLM.
So besides F1 we report how many true lines fall below 0.01 (they never reach the LLM).
"""

from __future__ import annotations

import numpy as np
from sklearn.metrics import f1_score, precision_score, recall_score

from v5_data import KINDS, split_rows, targets

COLS = {"G": 0, "S": 1, "I": 2, "any": None}
GRID = list(np.round(np.arange(.05, .951, .01), 3)) + list(np.round(np.arange(.955, .996, .005), 3))
HIGH, LOW = .9, .01


def pick_threshold(y, s, min_recall=.85):
    best = (.5, -1.)
    for t in GRID:
        p = (s >= t).astype(int)
        r, pr = recall_score(y, p, zero_division=0), precision_score(y, p, zero_division=0)
        if r >= min_recall and pr > best[1]:
            best = (float(t), pr)
    return best[0]


def boot_f1(y, p, jobs, n=1000, seed=1):
    rng = np.random.default_rng(seed)
    uj = np.unique(jobs)
    idx = {j: np.where(jobs == j)[0] for j in uj}
    out = []
    for _ in range(n):
        take = np.concatenate([idx[j] for j in rng.choice(uj, len(uj))])
        out.append(f1_score(y[take], p[take], zero_division=0))
    return np.percentile(out, [2.5, 97.5])


def middle_size(p, y, high=HIGH, max_miss=1):
    """Lines between the two online cut-offs when the low one may drop at most `max_miss` positives."""
    s, t = p.max(1), y.max(1)
    pos = np.sort(s[t == 1])
    low = float(pos[max_miss]) if len(pos) > max_miss else 0.0
    return int(((s >= low) & (s < high)).sum()), low


def _col(a, k):
    return a.max(1) if k is None else a[:, k]


def arrays(rows, label, preds):
    """Val/test (scores, targets) in file order, plus test job ids. Every val/test line needs a prediction."""
    by_id = {p["line_id"]: p for p in preds}
    parts = split_rows(rows)
    missing = [r["line_id"] for s in ("val", "test") for r in parts[s] if r["line_id"] not in by_id]
    if missing:
        raise ValueError(f"{len(missing)} val/test lines have no prediction, e.g. {missing[0]}")
    out = {}
    for s in ("val", "test"):
        ps = [by_id[r["line_id"]] for r in parts[s]]
        out[s] = (np.array([[p[k] for k in KINDS] for p in ps]),
                  np.array([targets(label[r["line_id"]]) for r in parts[s]]),
                  {seed: np.array([p["by_seed"][seed] for p in ps]) for seed in ps[0].get("by_seed", {})} if ps else {})
    jobs = np.array([r["job_id"] for r in parts["test"]])
    return out, jobs


def evaluate(rows, label, preds) -> tuple[dict, str]:
    """Flat metrics (MLflow-ready) and a readable report."""
    parts, jobs = arrays(rows, label, preds)
    (pv, yv, pv_seed), (pt, yt, pt_seed) = parts["val"], parts["test"]
    m, lines = {}, ["class | test positives | threshold | precision | recall | test F1 [95% CI] | noise kept | P/R at 0.5"]
    for name, k in COLS.items():
        t = pick_threshold(_col(yv, k), _col(pv, k))
        y, s = _col(yt, k), _col(pt, k)
        p, p5 = (s >= t).astype(int), (s >= .5).astype(int)
        lo, hi = boot_f1(y, p, jobs)
        m.update({
            f"test_f1_{name}": f1_score(y, p, zero_division=0),
            f"test_precision_{name}": precision_score(y, p, zero_division=0),
            f"test_recall_{name}": recall_score(y, p, zero_division=0),
            f"test_f1_ci_low_{name}": float(lo), f"test_f1_ci_high_{name}": float(hi),
            f"threshold_{name}": t,
            f"test_noise_kept_{name}": int(((p == 1) & (y == 0)).sum()),
            f"test_positives_{name}": int(y.sum()),
        })
        hi_, lo_ = s >= HIGH, s < LOW
        mid = ~hi_ & ~lo_
        m.update({
            f"band_keep_{name}": int(hi_.sum()), f"band_keep_correct_{name}": int((hi_ & (y == 1)).sum()),
            f"band_llm_{name}": int(mid.sum()), f"band_llm_positives_{name}": int((mid & (y == 1)).sum()),
            f"band_drop_{name}": int(lo_.sum()), f"band_drop_missed_{name}": int((lo_ & (y == 1)).sum()),
        })
        lines.append(f"{name} | {int(y.sum())} | {t:.3f} | {m[f'test_precision_{name}']:.3f} | {m[f'test_recall_{name}']:.3f} | "
                     f"{m[f'test_f1_{name}']:.3f} [{lo:.2f}, {hi:.2f}] | {m[f'test_noise_kept_{name}']} | "
                     f"{precision_score(y, p5, zero_division=0):.3f}/{recall_score(y, p5, zero_division=0):.3f}")
    lines += ["", "each seed alone (any; threshold chosen on val):"]
    for seed in sorted(pt_seed):
        t = pick_threshold(yv.max(1), pv_seed[seed].max(1))
        f1 = f1_score(yt.max(1), (pt_seed[seed].max(1) >= t).astype(int), zero_division=0)
        mid, _ = middle_size(pt_seed[seed], yt)
        m[f"seed{seed}_test_f1_any"], m[f"seed{seed}_middle_rows"] = f1, mid
        lines.append(f"  seed {seed}: test F1 {f1:.3f}  middle band {mid} lines")
    m["middle_rows"], m["middle_low"] = middle_size(pt, yt)
    lines.append(f"  averaged: middle band {m['middle_rows']} lines (low line {m['middle_low']:.3f})")
    lines += ["", f"online bands on test (>= {HIGH} keep, < {LOW} drop, rest to the LLM):"]
    for name in COLS:
        lines.append(f"  {name}: keep {m[f'band_keep_{name}']} (correct {m[f'band_keep_correct_{name}']}); "
                     f"LLM {m[f'band_llm_{name}']} (positives {m[f'band_llm_positives_{name}']}); "
                     f"drop {m[f'band_drop_{name}']} (missed positives {m[f'band_drop_missed_{name}']} / {m[f'test_positives_{name}']})")
    return {k: float(v) for k, v in m.items()}, "\n".join(lines)


# The gate a new model must pass to be registered and deployed. Production is whatever version
# carries the "production" alias. Quality: the margins are the noise seen across seeds and the CI
# width. Cost: lines between the two cut-offs each cost an LLM judgment, so at most 10% more of them.
GATE = {"any_f1_margin": 0.02, "class_f1_margin": 0.03, "extra_missed": 5, "llm_lines_ratio": 1.10}


def gate(new: dict, prod: dict | None, rules: dict = GATE) -> tuple[bool, list[str]]:
    """(passed, one line per check). With no production model yet, only sanity floors apply."""
    checks = []
    if prod is None:
        ok = new["test_f1_any"] >= 0.8
        return ok, [f"no production model; any F1 {new['test_f1_any']:.3f} >= 0.800: {'pass' if ok else 'FAIL'}"]
    floor = prod["test_f1_any"] - rules["any_f1_margin"]
    checks.append((new["test_f1_any"] >= floor, f"any F1 {new['test_f1_any']:.3f} >= production {prod['test_f1_any']:.3f} - {rules['any_f1_margin']}"))
    for k in KINDS:
        floor = prod[f"test_f1_{k}"] - rules["class_f1_margin"]
        checks.append((new[f"test_f1_{k}"] >= floor,
                       f"{k} F1 {new[f'test_f1_{k}']:.3f} >= production {prod[f'test_f1_{k}']:.3f} - {rules['class_f1_margin']}"))
    cap = prod["band_drop_missed_any"] + rules["extra_missed"]
    checks.append((new["band_drop_missed_any"] <= cap,
                   f"true lines dropped below {LOW}: {int(new['band_drop_missed_any'])} <= production {int(prod['band_drop_missed_any'])} + {rules['extra_missed']}"))
    cap = prod["band_llm_any"] * rules["llm_lines_ratio"]
    checks.append((new["band_llm_any"] <= cap,
                   f"lines sent to the LLM: {int(new['band_llm_any'])} <= production {int(prod['band_llm_any'])} x {rules['llm_lines_ratio']}"))
    return all(ok for ok, _ in checks), [f"{msg}: {'pass' if ok else 'FAIL'}" for ok, msg in checks]
