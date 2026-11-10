"""Re-pick a trained model's decision threshold from its saved val scores, without retraining.

Uses the shared rule in train.py (pick_threshold: best val precision with val recall >= min_recall, on the extended
grid up to 0.995) and the same val labels the model was trained with (read from its metrics.json config).
Rewrites the 'pred' field of predictions.jsonl and the threshold / val metrics in metrics.json, and the threshold
stored in model.joblib or model.pt. Scores are not changed.

Run from the repository root:
    uv run --project src/line-classifier --extra nn python src/line-classifier/set_threshold.py out/line-classifier/<name>
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import load_rows, pick_threshold, scores  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dirs", nargs="+", type=Path, help="model output folders (with predictions.jsonl and metrics.json)")
    args = ap.parse_args()
    for d in args.dirs:
        metrics = json.loads((d / "metrics.json").read_text(encoding="utf-8"))
        cfg = metrics["config"]
        rows = load_rows("llm", cfg.get("guide", "line-guide-v2"), int(cfg.get("extra") or 0),
                         fix=not cfg.get("no_fix", False))
        y = {r["line_id"]: r["y"] for r in rows if r["split"] == "val" and r["y"] is not None}
        preds = [json.loads(x) for x in (d / "predictions.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
        val = [p for p in preds if p["line_id"] in y]
        yv = np.array([y[p["line_id"]] for p in val])
        sv = np.array([p["score"] for p in val])
        old = metrics["threshold"]
        threshold, found = pick_threshold(yv, sv, float(cfg.get("min_recall", 0.85)))
        if not found:
            print(f"{d.name}: note: no threshold reaches the recall floor; using 0.5")
        with open(d / "predictions.jsonl", "w", encoding="utf-8") as f:
            for p in preds:
                p["pred"] = int(p["score"] >= threshold)
                f.write(json.dumps(p) + "\n")
        metrics.update(threshold=threshold, previous_threshold=old, threshold_rule="pick_threshold (grid up to 0.995)",
                       val=scores(yv, (sv >= threshold).astype(int)), val_at_05=scores(yv, (sv >= 0.5).astype(int)))
        metrics.pop("val_at_0.5", None)
        metrics["val_at_0.5"] = metrics.pop("val_at_05")
        (d / "metrics.json").write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
        for name in ("model.joblib", "model.pt"):
            path = d / name
            if not path.exists():
                continue
            if name == "model.joblib":
                import joblib
                import train
                setattr(sys.modules["__main__"], "Features", train.Features)   # model 1 pickles train.Features
                obj = joblib.load(path)
                obj["threshold"] = threshold
                joblib.dump(obj, path)
            else:
                try:
                    import torch
                except ImportError:
                    print(f"{d.name}: torch not installed, model.pt keeps threshold {old} (run with --extra nn)")
                    continue
                obj = torch.load(path, map_location="cpu", weights_only=False)
                obj["threshold"] = threshold
                torch.save(obj, path)
        print(f"{d.name}: threshold {old} -> {threshold}; val {metrics['val']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
