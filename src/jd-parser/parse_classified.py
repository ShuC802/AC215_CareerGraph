"""Local opt-in command; consumes saved classifier output, never launches a cloud pipeline."""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "schemas"), str(ROOT / "shared")]

from candidate_selection import ALIASES, SkillVocabulary, select_lines  # noqa: E402 - local module paths
from classified_parser import parse_selected  # noqa: E402 - local module paths


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--input", type=Path, required=True, help="Original Job JSON or snapshot array")
    cli.add_argument("--job-id", help="Required when input contains more than one job")
    cli.add_argument("--predictions", type=Path, required=True, help="Saved /predict JSON for this exact JD")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--threshold", type=float, default=0.01)
    cli.add_argument("--aliases", type=Path, default=ALIASES)
    cli.add_argument("--selection-only", action="store_true", help="Write trace without LLM extraction")
    cli.add_argument("--model", help="LLM used only for candidates requiring structuring")
    args = cli.parse_args()
    if args.output.exists():
        cli.error("Output already exists")
    payload = json.loads(args.input.read_text(encoding="utf-8"))
    jobs = payload if isinstance(payload, list) else [payload]
    matches = [job for job in jobs if args.job_id is None or job["job_id"] == args.job_id]
    if len(matches) != 1:
        cli.error("Select exactly one original job with --job-id")
    job = SimpleNamespace(**matches[0])
    vocabulary = SkillVocabulary(args.aliases)
    selection = select_lines(job.description_text,
        json.loads(args.predictions.read_text(encoding="utf-8")), threshold=args.threshold, vocabulary=vocabulary)
    result = {"job_id": job.job_id, "snapshot_id": job.snapshot_id, "selection": selection.to_dict()}
    if not args.selection_only:
        from parse_jobs import OpenAICompatibleJDClient  # shared .env handling
        result["parsed"] = parse_selected(job, selection, OpenAICompatibleJDClient(),
            model=args.model or os.environ.get("OPENAI_MODEL"), vocabulary=vocabulary).model_dump()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as file:
        json.dump(result, file, ensure_ascii=False, indent=2)


if __name__ == "__main__":
    main()
