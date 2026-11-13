"""Assemble the Cloud Run build folder: code needed for inference + the model folders (which are not in git).

    python src/line-classifier-api/prepare_build.py \
        --served out/line-classifier/colab/finetune-bge-small-en-v1.5-lr3e-05-e5-s1-extra300-pfix \
        --fallback out/line-classifier/tfidf-lr-basic-C4.0-extra300-pfix

Writes out/line-classifier-api-build/ (repository layout + models/served + models/fallback + Dockerfile), then deploy:
    gcloud run deploy careergraph-line-classifier --source out/line-classifier-api-build --region us-central1 \
        --memory 2Gi --cpu 2 --timeout 60 --max-instances 2 --allow-unauthenticated
Switch to the light model without rebuilding:  --update-env-vars MODEL_DIR=/app/models/fallback
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CODE = ["schemas/models.py", "src/jd-parser/clause_router.py", "src/line-classifier/classify.py",
        "src/line-classifier/train.py", "src/line-classifier/train_embed.py", "src/line-classifier/train_transformer.py",
        "src/line-classifier-api/app.py", "src/line-classifier-api/requirements.txt"]
SKIP = {"model.pt", "predictions.jsonl"}   # training-only files: weights are in encoder/ + head.pt after export


def copy_model(src: Path, dst: Path) -> None:
    if not ((src / "head.pt").exists() and (src / "encoder").is_dir()) and not (src / "model.joblib").exists():
        raise SystemExit(f"{src}: needs encoder/ + head.pt (run export_finetuned.py) or model.joblib")
    shutil.copytree(src, dst, ignore=lambda d, names: [n for n in names if n in SKIP])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--served", type=Path, required=True, help="model folder served by default")
    ap.add_argument("--fallback", type=Path, help="optional second model folder (e.g. model 1, no torch needed)")
    ap.add_argument("--out", type=Path, default=ROOT / "out/line-classifier-api-build")
    args = ap.parse_args()

    if args.out.exists():
        shutil.rmtree(args.out)
    for rel in CODE:
        (args.out / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, args.out / rel)
    shutil.copy2(ROOT / "src/line-classifier-api/Dockerfile", args.out / "Dockerfile")
    (args.out / ".gcloudignore").write_text("# upload everything in this folder\n", encoding="utf-8")
    copy_model(args.served, args.out / "models/served")
    if args.fallback:
        copy_model(args.fallback, args.out / "models/fallback")
    size = sum(p.stat().st_size for p in args.out.rglob("*") if p.is_file()) / 2**20
    print(f"Wrote {args.out} ({size:.0f} MB). Deploy with:\n"
          f"  gcloud run deploy careergraph-line-classifier --source {args.out} --region us-central1 "
          f"--memory 2Gi --cpu 2 --timeout 60 --max-instances 2 --allow-unauthenticated")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
