"""Make a fine-tuned model folder (model 3) self-contained for serving: no Hugging Face download at load time.

Writes <model folder>/encoder/ (the fine-tuned encoder weights, config and tokenizer, via save_pretrained) and
<model folder>/head.pt (classification layer, simple-feature scaling, max length, threshold). classify.py then loads
the model from these files alone; model.pt is no longer needed for serving.

Run from the repository root (needs the "nn" extra; the base model is downloaded once, then overwritten by the
fine-tuned weights):
    uv run --project src/line-classifier --extra nn python src/line-classifier/export_finetuned.py out/line-classifier/<name>
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("model_dir", type=Path)
    args = ap.parse_args()

    import torch
    from transformers import AutoTokenizer
    from train_transformer import build_model

    obj = torch.load(args.model_dir / "model.pt", map_location="cpu", weights_only=False)
    model = build_model(obj["base"], 6, revision=obj.get("base_revision"))
    model.load_state_dict(obj["state_dict"])
    enc_dir = args.model_dir / "encoder"
    model.encoder.save_pretrained(enc_dir)
    AutoTokenizer.from_pretrained(obj["base"], revision=obj.get("base_revision")).save_pretrained(enc_dir)
    torch.save({"head": model.head.state_dict(), "base": obj["base"],
                "base_revision": obj.get("base_revision"), "max_len": obj["max_len"],
                "simple_mean": obj["simple_mean"], "simple_std": obj["simple_std"], "threshold": obj["threshold"],
                "config": obj["config"]}, args.model_dir / "head.pt")
    print(f"Wrote {enc_dir}/ and {args.model_dir / 'head.pt'}; serve with classify.LineClassifier('{args.model_dir}')")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
