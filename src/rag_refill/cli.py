"""The rag-refill command line."""

import argparse
import json
import sqlite3
import sys
from dataclasses import asdict

from .demo import demo
from .encoders import Ollama
from .index import Index, Plan


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="rag-refill",
        description="Refresh a local retrieval index and resume completed embedding batches.",
    )
    commands = parser.add_subparsers(dest="action", required=True)
    for name, description in (
        ("demo", "Run a complete offline update and simulated outage in a temporary directory"),
        ("plan", "Show pending changes without writing or calling a model"),
        ("sync", "Build or refresh a searchable index"),
        ("search", "Search only the last fully published generation"),
    ):
        cmd = commands.add_parser(name, help=description, description=description)
        cmd.add_argument("--json", action="store_true", help="Print machine-readable results")
        if name == "demo":
            continue
        cmd.add_argument(
            "--db", default="rag-refill.sqlite3", help="SQLite path (default: %(default)s)"
        )
        cmd.add_argument(
            "--ollama",
            metavar="MODEL",
            help="Use a model on localhost:11434 instead of lexical search",
        )
        if name == "search":
            cmd.add_argument("query")
            cmd.add_argument(
                "--limit", type=int, default=5, help="Maximum distinct texts (default: 5)"
            )
            continue
        cmd.add_argument("root", help="Folder of Markdown and UTF-8 text files")
        cmd.add_argument(
            "--max-chars", type=int, default=1200, help="Maximum passage length (default: 1200)"
        )
        if name == "plan":
            cmd.add_argument("--check", action="store_true", help="Exit 1 if a refresh is needed")
        else:
            cmd.add_argument(
                "--batch-size", type=int, default=32, help="Texts per checkpoint (default: 32)"
            )
            cmd.add_argument(
                "--allow-empty", action="store_true", help="Permit publishing an empty index"
            )
            cmd.add_argument(
                "--replace-encoder",
                action="store_true",
                help="Allow replacing the active encoder space",
            )
    return parser


def _show(plan: Plan) -> None:
    print(f"Generation {plan.generation} | requested encoder {plan.space}")
    print(f"{plan.passages} passages | {plan.unique_texts} unique texts")
    print(f"Reuse {plan.reused} | embed {plan.to_embed} | prune {plan.to_prune} vectors")
    if plan.space_changed:
        print("Encoder change requires sync --replace-encoder")
    for action, paths in (("+", plan.added), ("~", plan.modified), ("-", plan.removed)):
        for path in paths:
            print(f"{action} {path}")
    if not plan.needs_sync:
        print("Up to date")


def _run(args: argparse.Namespace) -> int:
    if args.action == "demo":
        report = demo()
        if args.json:
            print(json.dumps(report))
        else:
            for stage, fields in report.items():
                if isinstance(fields, dict):
                    print(
                        f"{stage:12}"
                        + " | ".join(f"{key}={value}" for key, value in fields.items())
                    )
        return 0
    index = Index(args.db, Ollama(args.ollama) if args.ollama is not None else None)
    if args.action == "plan":
        plan = index.plan(args.root, max_chars=args.max_chars)
        if args.json:
            print(json.dumps(asdict(plan)))
        else:
            _show(plan)
        return int(args.check and plan.needs_sync)
    if args.action == "sync":
        result = index.sync(
            args.root,
            max_chars=args.max_chars,
            batch_size=args.batch_size,
            allow_empty=args.allow_empty,
            replace_encoder=args.replace_encoder,
        )
        if args.json:
            print(json.dumps(asdict(result)))
        else:
            _show(result.plan)
            if result.plan.needs_sync:
                print(
                    f"Published generation {result.generation} | "
                    f"embedded {result.embedded} in {result.batches} batches"
                )
        return 0

    hits = index.search(args.query, limit=args.limit)
    if args.json:
        print(json.dumps([asdict(hit) for hit in hits]))
    else:
        for hit in hits:
            print(f"{hit.score:.4f}  {hit.text}")
            for source in hit.sources:
                print(f"        {source.path} [{source.start}:{source.end}]")
        if not hits:
            print("The active index is empty")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return _run(args)
    except (OSError, sqlite3.Error, ValueError, RuntimeError) as error:
        message = str(error)
        print(
            json.dumps({"error": message}) if args.json else f"rag-refill: {message}",
            file=sys.stderr,
        )
        return 2
