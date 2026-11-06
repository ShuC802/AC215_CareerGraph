"""CLI entry points for Tracker export and each independent cloud pipeline step."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .export_tracker import export_tracker
from .ingest import ingest, validate_export
from .indexing import index_run
from .launch import launch
from .parsing import audit_run, parse_run
from .publish import publish
from .preprocessing import check_jds, finalize_preprocessing, screen_titles
from .source_enrichment import refresh_source_jds
from .storage import ObjectStore


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--store", required=True, help="Local directory or gs://bucket/prefix")
    commands = cli.add_subparsers(dest="command", required=True)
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
    launch_cli.add_argument("--mode", choices=("preprocess", "full"), default="preprocess")
    launch_cli.add_argument("--template", required=True)
    launch_cli.add_argument("--pipeline-root", required=True)
    launch_cli.add_argument("--service-account", required=True)
    launch_cli.add_argument("--run-id")
    for name in ("parse", "audit", "index", "publish"):
        stage = commands.add_parser(name)
        stage.add_argument("--run-id", required=True)
        if name in {"parse", "audit"}:
            stage.add_argument("--model", required=True)
        if name == "index":
            stage.add_argument("--project", help="GCP project for Vertex embeddings")
    args = cli.parse_args()
    store = ObjectStore(args.store)
    if args.command == "export-tracker":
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
                        service_account=args.service_account, run_id=args.run_id)
    elif args.command == "parse":
        result = parse_run(store, args.run_id, args.model)
    elif args.command == "audit":
        result = audit_run(store, args.run_id, args.model)
    elif args.command == "index":
        result = index_run(store, args.run_id, project=args.project)
    else:
        result = publish(store, args.run_id)
    print(json.dumps(result, ensure_ascii=False, sort_keys=True, indent=2))


if __name__ == "__main__":
    main()
