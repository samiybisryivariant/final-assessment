from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

from .config import Settings
from .service import RAGService


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Standalone local RAG demo")
    root.add_argument("--vector-dir", type=Path, default=None)
    commands = root.add_subparsers(dest="command", required=True)

    build = commands.add_parser("build", help="index .txt documents")
    build.add_argument("--documents", type=Path, required=True)

    ask = commands.add_parser("ask", help="answer one question")
    ask.add_argument("--question", required=True)
    return root


def run(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    settings = Settings.from_env()
    if args.vector_dir is not None:
        settings = replace(settings, vector_dir=args.vector_dir)
    service = RAGService(settings)
    try:
        if args.command == "build":
            result = service.build(args.documents)
        else:
            result = service.ask(args.question)
    except Exception as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, ensure_ascii=False))
    return 0


def main() -> None:
    raise SystemExit(run())


if __name__ == "__main__":
    main()
