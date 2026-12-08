"""Score the lines of one job description with a trained line classifier (model 1, 2 or 3).

This is the inference entry point for the pipeline / API. It splits the JD text into lines exactly as
export_lines.py does (same bullet and heading rules from the JD parser), builds the same inputs the model
was trained on, and returns one score per line plus keep = score >= the model's val-chosen threshold.

    from classify import LineClassifier
    clf = LineClassifier("out/line-classifier/<model folder>")
    lines = clf.classify(job["description_text"])   # [{"line_no", "text", "section_heading", "is_heading", "score", "keep"}, ...]
    kept = [l["text"] for l in lines if l["keep"]]

Model folders: model 1 and 2 contain model.joblib; model 3 contains model.pt, or after export_finetuned.py
encoder/ + head.pt, which load without any download (needs the "nn" extra: torch + transformers).
Command line (prints JSON lines):
    uv run --project src/line-classifier python src/line-classifier/classify.py out/line-classifier/<name> --file jd.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

# Bump when line splitting, features, model construction or prediction change scores.
# The serving version (and so every score/parse cache key) is model files + this.
INFERENCE_VERSION = "line-classifier-inference-v1"

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "schemas"))
sys.path.insert(0, str(ROOT / "src" / "jd-parser"))
import clause_router as cr  # noqa: E402


def split_lines(description_text: str) -> list[dict]:
    """One row per non-empty line, with the fields the models use (same rules as export_lines.py)."""
    rows, heading_text, heading_kind = [], "", ""
    for number, raw in enumerate(description_text.splitlines(), 1):
        if not raw.strip():
            continue
        had_bullet = bool(cr._BULLET.match(raw.strip()))
        text = cr._BULLET.sub("", raw.strip()).strip()
        if not text:
            continue
        kind = cr._heading(text)
        rows.append({"line_no": number, "text": text, "section_heading": heading_text, "section_kind": heading_kind,
                     "is_heading": int(kind is not None), "had_bullet": int(had_bullet), "n_words": len(text.split()),
                     "n_chars": len(text), "ends_with_colon": int(text.rstrip().endswith((":", "："))),
                     "has_digit": int(bool(re.search(r"\d", text)))})
        if kind is not None:
            heading_text, heading_kind = text, kind
    # per-job context features (used only by model 1 variants with the 'context' group)
    since, prev = 0, 0
    for k, r in enumerate(rows):
        r["rel_pos"] = k / max(1, len(rows) - 1)
        r["since_heading"], r["prev_is_heading"] = since, prev
        since = 0 if r["is_heading"] else since + 1
        prev = r["is_heading"]
    return rows


class LineClassifier:
    def __init__(self, model_dir: str | Path, device: str | None = None):
        self.dir = Path(model_dir)
        if (self.dir / "head.pt").exists() or (self.dir / "model.pt").exists():
            self._load_finetuned(device)
        elif (self.dir / "model.joblib").exists():
            import joblib
            import train
            setattr(sys.modules["__main__"], "Features", train.Features)   # model 1 pickles train.Features
            self.obj = joblib.load(self.dir / "model.joblib")
            self.kind = "embed" if "encoder" in self.obj else "tfidf"
            self.threshold = float(self.obj["threshold"])
            if self.kind == "embed":
                from train_embed import Encoder
                self.encoder = Encoder(self.obj["encoder"], ROOT / "out/line-classifier/_embeddings")
        else:
            raise FileNotFoundError(f"no model.joblib or model.pt in {self.dir}")

    def _load_finetuned(self, device):
        import torch
        from transformers import AutoTokenizer
        from train_transformer import Data, build_model
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        if (self.dir / "head.pt").exists():        # exported by export_finetuned.py: no download needed
            obj = torch.load(self.dir / "head.pt", map_location="cpu", weights_only=False)
            source = str(self.dir / "encoder")
            self.model = build_model(source, 6)
            self.model.head.load_state_dict(obj["head"])
        else:                                      # training output: rebuilds from the base model, then loads weights
            obj = torch.load(self.dir / "model.pt", map_location="cpu", weights_only=False)
            source = obj["base"]
            self.model = build_model(source, 6, revision=obj.get("base_revision"))
            self.model.load_state_dict(obj["state_dict"])
        self.model.to(self.device).eval()
        self.data = Data(AutoTokenizer.from_pretrained(source, revision=obj.get("base_revision")), obj["max_len"],
                         np.array(obj["simple_mean"], dtype=np.float32), np.array(obj["simple_std"], dtype=np.float32))
        self.kind, self.threshold = "finetune", float(obj["threshold"])

    def scores(self, rows: list[dict]) -> np.ndarray:
        if not rows:
            return np.zeros(0)
        if self.kind == "tfidf":
            return self.obj["clf"].predict_proba(self.obj["features"].transform(rows))[:, 1]
        if self.kind == "embed":
            from train_embed import matrix
            X = matrix(rows, self.encoder, self.obj.get("input", "separate"))
            return self.obj["clf"].predict_proba(self.obj["scaler"].transform(X))[:, 1]
        from train_transformer import predict
        return predict(self.model, self.data, rows, 32, self.device)

    def classify(self, description_text: str) -> list[dict]:
        rows = split_lines(description_text)
        out = []
        for r, s in zip(rows, self.scores(rows)):
            out.append({"line_no": r["line_no"], "text": r["text"], "section_heading": r["section_heading"],
                        "is_heading": r["is_heading"], "score": round(float(s), 4), "keep": bool(s >= self.threshold)})
        return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model_dir", type=Path)
    ap.add_argument("--file", type=Path, help="JD text file (default: read stdin)")
    args = ap.parse_args()
    text = args.file.read_text(encoding="utf-8") if args.file else sys.stdin.read()
    clf = LineClassifier(args.model_dir)
    for line in clf.classify(text):
        print(json.dumps(line, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
