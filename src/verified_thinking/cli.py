"""CLI entry point for verified-thinking."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys

from .config import VALID_ABSTAIN_POLICIES, VALID_MODES, VALID_PROSE_POLICIES, build_config
from .comparators import VALID_COMPARATORS
from .proxy import VerifiedThinkingServer


def _read_api_key(args: argparse.Namespace) -> str:
    if args.api_key:
        return args.api_key
    if args.api_key_file:
        return Path(args.api_key_file).expanduser().read_text(encoding="utf-8").strip()
    return os.environ.get("VERIFIED_THINKING_API_KEY", "").strip()


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="verified-thinking",
        description="OpenAI-compatible fast / deep / verified (2+1) thinking-mode proxy.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    serve = sub.add_parser("serve", help="Run the local OpenAI-compatible proxy")
    serve.add_argument(
        "--upstream",
        default=os.environ.get("VERIFIED_THINKING_UPSTREAM", "http://127.0.0.1:8080/v1"),
        help="Upstream OpenAI-compatible base URL (default: http://127.0.0.1:8080/v1)",
    )
    serve.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    serve.add_argument("--port", type=int, default=4040, help="Bind port (default: 4040)")
    serve.add_argument("--config", help="Optional JSON/YAML profile config file")
    serve.add_argument("--api-key", default="", help="Optional static Bearer token for upstream")
    serve.add_argument("--api-key-file", help="Path to file containing upstream Bearer token")
    serve.add_argument("--default-mode", choices=VALID_MODES, default="deep")
    serve.add_argument("--comparator", choices=VALID_COMPARATORS, default="auto")
    serve.add_argument("--abstain-policy", choices=VALID_ABSTAIN_POLICIES, default="best_effort")
    serve.add_argument("--prose-policy", choices=VALID_PROSE_POLICIES, default="downgrade")
    serve.add_argument("--timeout", type=float, default=600.0, help="Per-draw upstream timeout (seconds)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "serve":
        config = build_config(
            upstream_url=args.upstream,
            api_key=_read_api_key(args),
            host=args.host,
            port=args.port,
            timeout_seconds=args.timeout,
            default_mode=args.default_mode,
            comparator=args.comparator,
            abstain_policy=args.abstain_policy,
            prose_policy=args.prose_policy,
            config_file=args.config,
        )
        server = VerifiedThinkingServer((config.host, config.port), config)
        print(
            f"verified-thinking listening on http://{config.host}:{config.port} -> {config.normalized_upstream()}",
            flush=True,
        )
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            server.server_close()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
