"""Command line entry point: ska ingest | ask | keygen | mcp-stdio."""

from __future__ import annotations

import argparse
import json
import logging
import os
import secrets
import sys

from pathlib import Path

from .access import hash_key

DEMO_TEAMS = ("hr", "finance", "engineering")


def bootstrap_keys(directory: Path) -> None:
    """Create random demo keys once. Services read only the hashes; the plaintext is shown a single time."""
    hashed = directory / "api_keys.txt"
    if hashed.exists():
        print(f"API keys already exist in {directory}; keeping them.")
        return
    directory.mkdir(parents=True, exist_ok=True)
    lines, shown = [], []
    for team in DEMO_TEAMS:
        key = "ska_" + secrets.token_urlsafe(24)
        lines.append(f"{team}:demo-{team}:sha256={hash_key(key)}")
        shown.append(f"  {team:12s} {key}")
    plain = directory / "demo_keys.txt"
    plain.write_text("\n".join(shown) + "\n", encoding="utf-8")
    plain.chmod(0o600)
    hashed.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("Generated demo API keys (shown once; also saved in the secrets volume as demo_keys.txt):")
    print("\n".join(shown))


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=os.environ.get("SKA_LOG_LEVEL", "INFO"), stream=sys.stderr)
    parser = argparse.ArgumentParser(prog="ska")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("ingest", help="(re)build the search index from the documents folder")
    p.add_argument("--force", action="store_true")

    p = sub.add_parser("ask", help="ask one question; the team comes from SKA_API_KEY")
    p.add_argument("question")

    p = sub.add_parser("keygen", help="create an API key and print the SKA_API_KEYS entry for it")
    p.add_argument("--team", required=True)
    p.add_argument("--label", required=True)

    p = sub.add_parser("bootstrap-keys", help="first run only: create demo keys for hr, finance and engineering")
    p.add_argument("directory")

    sub.add_parser("mcp-stdio", help="run the MCP server over stdio; the team comes from SKA_API_KEY")

    args = parser.parse_args(argv)

    if args.cmd == "ingest":
        from .config import get_settings
        from .ingest import ensure_index

        manifest = ensure_index(get_settings(), force=args.force)
        print(json.dumps(manifest["report"], indent=2))
    elif args.cmd == "ask":
        from .service import build_services

        services = build_services()
        principal = services.auth.authenticate(os.environ.get("SKA_API_KEY"))
        if principal is None:
            raise SystemExit("SKA_API_KEY is missing or not a valid key.")
        result = services.agent.ask(principal, args.question)
        services.audit.record(
            team=principal.team, key_id=principal.key_id, tool="ask", query=args.question, outcome=result.outcome
        )
        print(result.answer)
        for i, c in enumerate(result.citations, 1):
            print(f"  [{i}] {c['title']} v{c['version']} ({c['date']}) - {c['section']}")
    elif args.cmd == "keygen":
        key = "ska_" + secrets.token_urlsafe(32)
        print(f"API key (shown once, store it safely): {key}")
        print(f"SKA_API_KEYS entry: {args.team}:{args.label}:sha256={hash_key(key)}")
    elif args.cmd == "bootstrap-keys":
        bootstrap_keys(Path(args.directory))
    elif args.cmd == "mcp-stdio":
        from .mcp_server import run_stdio

        run_stdio()


if __name__ == "__main__":
    main()
