"""CLI entry points for Tracker export and each independent cloud pipeline step."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from .export_tracker import export_tracker
from .history import import_history
from .ingest import ingest, validate_export
from .indexing import index_run
from .launch import launch
from .parsing import audit_run, parse_run, parse_legacy_run
from .parse_contract import ALIASES, ParseConfig
from .publish import publish
from .release import publish_parsed
from .preprocessing import check_jds, finalize_preprocessing, screen_titles
from .source_enrichment import refresh_source_jds
from .storage import ObjectStore


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", required=True, help="Local directory or gs://bucket/prefix")
    commands = cli.add_subparsers(dest="command", required=True)
    history = commands.add_parser("history", help="Import archived Tracker history and optionally prepare the current pool")
    history.add_argument("--from-date", required=True)
    history.add_argument("--through-date", default="latest")
    history.add_argument("--history-id")
    pool = history.add_mutually_exclusive_group()
    pool.add_argument("--prepare-current", action="store_true")
    pool.add_argument("--use-current-pool", action="store_true", help="Attach the already accepted prepared/current queue")
    export = commands.add_parser("export-tracker")
    export.add_argument("--db", type=Path, required=True)
    export.add_argument("--tracker-run", required=True)
    export.add_argument("--poll-started-at", required=True)
    ing = commands.add_parser("ingest")
    ing.add_argument("--tracker-run", required=True)
    ing.add_argument("--run-id", required=True)
    validate = commands.add_parser("validate-export")
    validate.add_argument("--tracker-run", required=True)
    validate.add_argument("--run-id", required=True)
    for name in ("screen-titles", "refresh-source-jds", "check-jds", "preprocess-finalize"):
        commands.add_parser(name).add_argument("--run-id", required=True)
    launch_cli = commands.add_parser("launch")
    launch_cli.add_argument("--project", required=True)
    launch_cli.add_argument("--region", default="us-central1")
    launch_cli.add_argument("--model")
    launch_cli.add_argument("--mode", choices=("preprocess", "full", "preprocess-parse"), default="preprocess")
    launch_cli.add_argument("--template", required=True)
    launch_cli.add_argument("--pipeline-root", required=True)
    launch_cli.add_argument("--service-account", required=True)
    launch_cli.add_argument("--run-id")
    for name in ("parse", "legacy-parse", "audit", "index", "publish"):
        stage = commands.add_parser(name)
        stage.add_argument("--run-id", required=name != "parse")
        if name in {"parse", "legacy-parse", "audit"}:
            stage.add_argument("--model", required=True)
        if name == "parse":
            parsing = stage
        if name == "index":
            stage.add_argument("--project", help="GCP project for Vertex embeddings")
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
    if args.command == "history":
        result = import_history(store, args.from_date, args.through_date,
            history_id=args.history_id, prepare_current=args.prepare_current, use_current_pool=args.use_current_pool)
    elif args.command == "export-tracker":
        result = export_tracker(store, args.db, args.tracker_run, args.poll_started_at)
    elif args.command == "ingest":
        result = ingest(store, args.tracker_run, args.run_id)
    elif args.command == "validate-export":
        result = validate_export(store, args.tracker_run, args.run_id)
    elif args.command == "screen-titles":
        result = screen_titles(store, args.run_id)
    elif args.command == "refresh-source-jds":
        result = refresh_source_jds(store, args.run_id)
    elif args.command == "check-jds":
        result = check_jds(store, args.run_id)
    elif args.command == "preprocess-finalize":
        result = finalize_preprocessing(store, args.run_id)
    elif args.command == "launch":
        result = launch(store, project=args.project, region=args.region, model=args.model,
                        mode=args.mode, template_path=args.template, pipeline_root=args.pipeline_root,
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
        result = parse_run(store, args.run_id, args.model, config=config, parse_run_id=args.parse_run_id)
    elif args.command == "legacy-parse":
        result = parse_legacy_run(store, args.run_id, args.model)
    elif args.command == "audit":
        result = audit_run(store, args.run_id, args.model)
    elif args.command == "index":
        result = index_run(store, args.run_id, project=args.project)
    elif args.command == "publish-parsed":
        if not (args.parse_run_id or args.summary_key):
            cli.error("publish-parsed needs --parse-run-id or --summary-key")
        result = publish_parsed(store, parse_run_id=args.parse_run_id, summary_key=args.summary_key,
                                project=args.project, allow_degraded=args.allow_degraded,
                                move_pointer=not args.no_pointer)
    else:
        result = publish(store, args.run_id)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
