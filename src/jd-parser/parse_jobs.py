"""Run the JD parser on one job or a snapshot array, producing JSONL."""

import argparse
import json
import logging
import os
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "schemas"))
sys.path.insert(0, str(ROOT / "shared"))

from jd_parser import PARSER_VERSION, parse_job  # noqa: E402
from job_store import connect, import_snapshot, load_jobs, saved_parse, save_parse  # noqa: E402
from llm_client import call_json  # noqa: E402


class OpenAICompatibleJDClient:
    """Adapt the shared chat-completions client to the parser's model interface."""

    models = None

    def __init__(self):
        self.models = self

    def generate_content(self, *, model, contents, config):
        payload = call_json([
            {"role": "system", "content": config["system_instruction"]},
            {"role": "user", "content": contents},
        ], model)
        return SimpleNamespace(text=json.dumps(payload))


def parse_jobs(input_path, output_path, client, *, model, limit=None, db_path=None):
    output_path = Path(output_path)
    if output_path.exists():
        raise FileExistsError(f"Output already exists: {output_path}")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")
    jobs = load_jobs(input_path)
    jobs = jobs[:limit]
    db = connect(db_path) if db_path else None
    if db is not None:
        import_snapshot(db, input_path)
    lines = []
    try:
        for index, job in enumerate(jobs, start=1):
            result = saved_parse(db, job, PARSER_VERSION, model) if db is not None else None
            if result is None:
                result = parse_job(job, client, model=model)
                if db is not None:
                    save_parse(db, job, result, model=model)
                logging.info("Parsed %s (%d/%d)", job.job_id, index, len(jobs))
            else:
                logging.info("Reused %s (%d/%d)", job.job_id, index, len(jobs))
            lines.append(result.model_dump_json())
    finally:
        if db is not None:
            db.close()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("x", encoding="utf-8") as output:
        output.writelines(line + "\n" for line in lines)
    logging.info("Wrote %d jobs to %s using %s", len(lines), output_path, model)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model", default=os.getenv("OPENAI_MODEL"))
    parser.add_argument("--limit", type=int, help="Process only the first N jobs")
    parser.add_argument("--db", type=Path, default=ROOT / "out" / "careergraph.sqlite",
                        help="SQLite progress and version store")
    args = parser.parse_args()
    if not args.model:
        parser.error("Set OPENAI_MODEL or pass --model")
    if not os.getenv("OPENAI_BASE_URL") and not os.getenv("OPENAI_API_KEY"):
        parser.error("Set OPENAI_BASE_URL for GCP MaaS, or OPENAI_API_KEY for another provider")

    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    parse_jobs(args.input, args.output, OpenAICompatibleJDClient(), model=args.model,
               limit=args.limit, db_path=args.db)


if __name__ == "__main__":
    main()
