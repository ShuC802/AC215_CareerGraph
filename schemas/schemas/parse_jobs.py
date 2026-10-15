"""Run the JD parser on one job or a snapshot array, producing JSONL."""

import argparse
import json
import logging
import os
from pathlib import Path

from jd_parser import parse_job
from models import Job


def parse_jobs(input_path, output_path, client, *, model, limit=None):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    records = json.loads(Path(input_path).read_text(encoding="utf-8"))
    if isinstance(records, dict):
        records = [records]
    if not isinstance(records, list):
        raise ValueError("Input must be a job object or an array of jobs")
    jobs = [Job.model_validate(record) for record in records]
    jobs = jobs[:limit]
    lines = []
    for index, job in enumerate(jobs, start=1):
        result = parse_job(job, client, model=model)
        lines.append(result.model_dump_json())
        logging.info("Parsed %s (%d/%d)", job.job_id, index, len(jobs))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output:
        output.writelines(line + "\n" for line in lines)
    logging.info("Wrote %d jobs to %s using %s", len(lines), output_path, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--limit", type=int, help="Process only the first N jobs")
    parser.add_argument("--project", default=os.getenv("GCP_PROJECT"))
    parser.add_argument("--location", default=os.getenv("GCP_LOCATION", "global"))
    args = parser.parse_args()
    if not args.project:
        parser.error("Set GCP_PROJECT or pass --project")
    from google import genai

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    with genai.Client(vertexai=True, project=args.project, location=args.location) as client:
        parse_jobs(args.input, args.output, client, model=args.model, limit=args.limit)


if __name__ == "__main__":
    main()
