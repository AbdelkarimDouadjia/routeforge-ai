"""RouteForge AI Command-Line Interface."""

from __future__ import annotations

import argparse
import ipaddress
import sys
from pathlib import Path
from typing import Any, Dict, Optional, Sequence

LOOPBACK_NAMES = {"localhost"}

BOUNDARY_NOTICE = (
    "RouteForge is supported only as a trusted, single-writer local service. "
    "Its demo API keys are public and provide no production authentication."
)


def is_loopback(host: str) -> bool:
    if host.lower() in LOOPBACK_NAMES:
        return True
    try:
        return ipaddress.ip_address(host).is_loopback
    except ValueError:
        return False


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="routeforge", description="RouteForge AI CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("experiments", help="Run frozen E01-E16 experiment suite")
    p_exp.add_argument("--data-root", type=Path, default=Path("data/xroutebench"))
    p_exp.add_argument("--results-dir", type=Path, default=Path("results"))

    p_srv = sub.add_parser(
        "serve",
        help="Run the RouteForge FastAPI service (frozen routing, loopback only by default)",
        description=BOUNDARY_NOTICE,
    )
    p_srv.add_argument("--host", default="127.0.0.1",
                       help="Loopback address to bind. Other addresses require --allow-non-loopback.")
    p_srv.add_argument("--db", default=":memory:")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--research", action="store_true",
                       help="Research mode: learners update model estimates from feedback. "
                            "Automatic strategy switching stays disabled.")
    p_srv.add_argument("--allow-non-loopback", action="store_true",
                       help="Bind a non-loopback address anyway. Unsupported: anyone who can reach "
                            "the port can use the public demo keys, including the admin key.")
    return parser


def serve_settings(args: argparse.Namespace) -> Dict[str, Any]:
    """Validate serve options and return create_app keyword arguments."""
    if not is_loopback(args.host) and not args.allow_non_loopback:
        raise SystemExit(
            f"Refusing to bind {args.host!r}: {BOUNDARY_NOTICE} "
            "Use a loopback address, or pass --allow-non-loopback to accept that risk."
        )
    return dict(data_root=Path("data/xroutebench"), warm_start=True,
                db_path=args.db, frozen=not args.research)


def main(argv: Optional[Sequence[str]] = None) -> None:
    args = build_parser().parse_args(argv)
    if args.cmd == "experiments":
        from routeforge.experiments.run_all import run_all_experiments

        run_all_experiments(data_root=args.data_root, results_dir=args.results_dir)
    elif args.cmd == "serve":
        settings = serve_settings(args)
        import uvicorn
        from routeforge.api.app import create_app

        mode = "frozen price-aware routing" if settings["frozen"] else (
            "RESEARCH mode: learners update from feedback, automatic switching disabled")
        print(f"RouteForge serve: {mode}. {BOUNDARY_NOTICE}", file=sys.stderr)
        if not is_loopback(args.host):
            print(f"WARNING: binding non-loopback address {args.host}. Unsupported.", file=sys.stderr)
        uvicorn.run(create_app(**settings), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
