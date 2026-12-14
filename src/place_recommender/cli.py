"""Command-line entry points for collection, training, evaluation and serving."""

import argparse
import logging
import os
import sys
import tomllib
from pathlib import Path
from zipfile import BadZipFile

from .io import event, read_json, write_json

PUBLIC = Path("data/raw/wikidata_india.json")
CATALOGUE = Path("data/processed/places.parquet")
ARTIFACT = Path("artifacts/places.npz")
CONFIG = Path("configs/recommender.toml")


def parser() -> argparse.ArgumentParser:
    cli = argparse.ArgumentParser(prog="place", description=__doc__)
    cli.add_argument("--config", type=Path, default=CONFIG)
    commands = cli.add_subparsers(dest="command", required=True)

    collect = commands.add_parser("collect", help="Collect a Wikidata snapshot")
    collect.add_argument("--cache", type=Path, default=Path("data/raw/wikidata"))
    collect.add_argument("--output", type=Path, default=PUBLIC)
    collect.add_argument("--states", type=Path, default=Path("configs/states.json"))
    collect.add_argument(
        "--categories", type=Path, default=Path("configs/wikidata_categories.json")
    )
    collect.add_argument("--limit-per-class", type=int, default=150)
    collect.add_argument("--page-size", type=int, default=150)
    collect.add_argument("--seed-id", action="append", default=[])

    prepare = commands.add_parser("prepare", help="Validate and write a Parquet catalogue")
    prepare.add_argument("--source", type=Path, default=PUBLIC)
    prepare.add_argument("--catalogue", type=Path, default=CATALOGUE)
    prepare.add_argument("--states", type=Path, default=Path("configs/states.json"))
    prepare.add_argument("--quality", type=Path, default=Path("data/processed/quality.json"))

    for command in ("train", "evaluate", "serve"):
        sub = commands.add_parser(command)
        sub.add_argument("--catalogue", type=Path, default=CATALOGUE)
        sub.add_argument("--artifact", type=Path, default=ARTIFACT)
        if command == "train":
            sub.add_argument("--semantic", action="store_true")
            sub.add_argument(
                "--download", action="store_true", help="Allow the pinned model download"
            )
        if command == "evaluate":
            sub.add_argument("--benchmark", type=Path, default=Path("data/evaluation/queries.json"))
            sub.add_argument("--output", type=Path, default=Path("data/evaluation/reports"))
            sub.add_argument("--k", type=int, default=5)
            sub.add_argument(
                "--controls", type=Path, default=Path("data/evaluation/unsupported_queries.json")
            )
        if command == "serve":
            sub.add_argument("--host", default=os.environ.get("PLACE_HOST", "127.0.0.1"))
            sub.add_argument("--port", type=int, default=os.environ.get("PLACE_PORT", "8000"))
            sub.add_argument("--model", default=os.environ.get("PLACE_MODEL", "lexical"))
    return cli


def run(args: argparse.Namespace) -> None:
    if args.command == "collect":
        from .collect import Client, collect

        result = collect(
            Client(args.cache),
            read_json(args.categories),
            read_json(args.states),
            args.limit_per_class,
            args.page_size,
            args.seed_id,
        )
        write_json(args.output, result)
        event("snapshot_written", path=str(args.output), count=len(result["destinations"]))
        return
    if args.command == "prepare":
        from .data import prepare

        quality = prepare(args.source, args.catalogue, set(read_json(args.states).values()))
        write_json(args.quality, quality)
        event("catalogue_prepared", path=str(args.catalogue), count=quality["rows"])
        return

    from .models import Ranking, train

    with args.config.open("rb") as stream:
        settings = Ranking(**tomllib.load(stream)["ranking"])
    if args.command == "train":
        train(
            args.catalogue,
            args.artifact,
            settings,
            semantic=args.semantic,
            offline=not args.download,
        )
        event("artifact_written", path=str(args.artifact), semantic=args.semantic)
    elif args.command == "evaluate":
        from .evaluation import evaluate

        evaluate(
            args.catalogue,
            args.artifact,
            args.benchmark,
            args.output,
            settings,
            args.k,
            args.controls,
        )
    else:
        from waitress import serve

        from .api import create_app

        if not 1 <= args.port <= 65535:
            raise ValueError("Port must be in the range 1–65535")
        app = create_app(args.catalogue, args.artifact, settings, args.model)
        serve(app, host=args.host, port=args.port, threads=4, expose_tracebacks=False)


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    args = parser().parse_args()
    try:
        run(args)
    except (OSError, ValueError, KeyError, TypeError, ImportError, RuntimeError, BadZipFile) as exc:
        event("command_failed", command=args.command, error=str(exc))
        sys.exit(1)


if __name__ == "__main__":
    main()
