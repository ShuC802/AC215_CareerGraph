"""CLI entry points for each step of the daily job pipeline.

collect -> state -> parse -> publish-parsed, plus launch (Cloud Run job started by Cloud Scheduler).
"""

from __future__ import annotations

import argparse
import json
import os

from .collect import collect
from .launch import launch
from .parse_contract import ALIASES, ParseConfig
from .prepared_parsing import parse_prepared_run
from .release import publish_parsed
from .state import state
from .storage import ObjectStore


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", required=True, help="Local directory or gs://bucket/prefix")
    commands = cli.add_subparsers(dest="command", required=True)
    collect_cli = commands.add_parser("collect", help="Poll the career pages and keep today's target jobs")
    collect_cli.add_argument("--run-id", required=True)
    collect_cli.add_argument("--workers", type=int, default=6)
    collect_cli.add_argument("--limit", type=int, help="Only the first N companies (testing)")
    collect_cli.add_argument("--providers", help="Comma-separated ATS to poll (default: all but workday)")
    commands.add_parser("state", help="Compare with the ledger and write the parse queue").add_argument(
        "--run-id", required=True)
    launch_cli = commands.add_parser("launch")
    launch_cli.add_argument("--project", required=True)
    launch_cli.add_argument("--region", default="us-central1")
    launch_cli.add_argument("--model", required=True)
    launch_cli.add_argument("--template", required=True)
    launch_cli.add_argument("--pipeline-root", required=True)
    launch_cli.add_argument("--service-account", required=True)
    launch_cli.add_argument("--run-id")
    parsing = commands.add_parser("parse")
    parsing.add_argument("--run-id", required=True)
    parsing.add_argument("--model", required=True)
    release_cli = commands.add_parser("publish-parsed",
        help="Publish an app release (jobs, JDRequirements, embeddings) from a union/ms2 parsing run")
    release_cli.add_argument("--parse-run-id", help="Use the latest finished execution of this parsing run")
    release_cli.add_argument("--summary-key", help="Exact parsing summary.json key (overrides --parse-run-id)")
    release_cli.add_argument("--project", help="GCP project for Vertex embeddings")
    release_cli.add_argument("--allow-degraded", action="store_true")
    release_cli.add_argument("--no-pointer", action="store_true", help="Write the release but do not move live/current.json")
    for command in [parsing, launch_cli]:
        command.add_argument("--classifier-url", default=os.getenv("CAREERGRAPH_CLASSIFIER_URL", ""))
        command.add_argument("--backup-url", default=os.getenv("CAREERGRAPH_CLASSIFIER_BACKUP_URL") or None)
    parsing.add_argument("--parse-run-id", help="Resume this frozen parsing run, even if endpoint metadata is unavailable")
    parsing.add_argument("--threshold", type=float, default=0.01)
    parsing.add_argument("--job-timeout", type=float, default=300)
    parsing.add_argument("--concurrency", type=int, default=2)
    parsing.add_argument("--aliases", default=str(ALIASES))
    parsing.add_argument("--max-attempts", type=int, default=3)
    parsing.add_argument("--classifier-timeout", type=float, default=30)
    parsing.add_argument("--llm-timeout", type=float, default=60)
    parsing.add_argument("--max-failure-rate", type=float, default=0.05)
    parsing.add_argument("--max-carry-rate", type=float, default=0.2)
    parsing.add_argument("--parser", choices=("union", "ms2"), default="union",
                         help="union: MS2 rules + classifier rescue (default); ms2: rules only (baseline)")
    parsing.add_argument("--rescue-reasons", default=None,
                         help="Comma-separated router ignore reasons the classifier may overturn (union only)")
    args = cli.parse_args()
    store = ObjectStore(args.store)
    if args.command == "collect":
        result = collect(store, args.run_id, workers=args.workers, limit=args.limit, providers=args.providers)
    elif args.command == "state":
        result = state(store, args.run_id)
    elif args.command == "launch":
        result = launch(store, project=args.project, region=args.region, model=args.model,
                        template_path=args.template, pipeline_root=args.pipeline_root,
                        service_account=args.service_account, run_id=args.run_id,
                        classifier_url=args.classifier_url, classifier_backup_url=args.backup_url)
    elif args.command == "parse":
        config = ParseConfig(model=args.model,
            classifier_url=args.classifier_url, backup_url=args.backup_url or None, threshold=args.threshold,
            job_timeout=args.job_timeout, concurrency=args.concurrency,
            aliases=args.aliases, max_attempts=args.max_attempts,
            classifier_timeout=args.classifier_timeout, llm_timeout=args.llm_timeout,
            max_failure_rate=args.max_failure_rate, max_carry_rate=args.max_carry_rate,
            parser=args.parser, **({} if args.rescue_reasons is None else
                                   {"rescue_reasons": tuple(r.strip() for r in args.rescue_reasons.split(",") if r.strip())}))
        result = parse_prepared_run(store, config, run_id=args.run_id, parse_run_id=args.parse_run_id)
    elif args.command == "publish-parsed":
        if not (args.parse_run_id or args.summary_key):
            cli.error("publish-parsed needs --parse-run-id or --summary-key")
        result = publish_parsed(store, parse_run_id=args.parse_run_id, summary_key=args.summary_key,
                                project=args.project, allow_degraded=args.allow_degraded,
                                move_pointer=not args.no_pointer)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
