"""Zip the code and label files needed to run the line-classifier training scripts elsewhere (e.g. a Colab GPU).

Run from the repository root:  python src/line-classifier/make_colab_bundle.py
Output: out/colab/line_classifier_bundle.zip (about 5 MB). Contains no credentials and no test gold labels.
"""

import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FILES = [f"src/line-classifier/{n}" for n in ("train.py", "train_embed.py", "train_transformer.py", "classify.py",
                                              "set_threshold.py", "evaluate.py")] \
    + ["src/jd-parser/clause_router.py", "schemas/models.py"] \
    + [f"data/labels/lines/{n}" for n in ("lines.jsonl", "labels_llm.jsonl", "labels_llm_fix.jsonl", "extra_lines.jsonl")]

out = ROOT / "out/colab/line_classifier_bundle.zip"
out.parent.mkdir(parents=True, exist_ok=True)
with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
    for f in FILES:
        z.write(ROOT / f, f)
print(f"Wrote {out} ({out.stat().st_size // 1024} KB)")
