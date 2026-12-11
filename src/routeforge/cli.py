"""RouteForge AI Command-Line Interface."""

from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(prog="routeforge", description="RouteForge AI CLI")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_exp = sub.add_parser("experiments", help="Run frozen E01-E16 experiment suite")
    p_exp.add_argument("--data-root", type=Path, default=Path("data/xroutebench"))
    p_exp.add_argument("--results-dir", type=Path, default=Path("results"))

    p_srv = sub.add_parser("serve", help="Run RouteForge FastAPI service")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--db", default=":memory:")
    p_srv.add_argument("--port", type=int, default=8000)

    args = parser.parse_args()
    if args.cmd == "experiments":
        from routeforge.experiments.run_all import run_all_experiments

        run_all_experiments(data_root=args.data_root, results_dir=args.results_dir)
    elif args.cmd == "serve":
        import uvicorn
        from routeforge.api.app import create_app

        uvicorn.run(create_app(data_root=Path("data/xroutebench"), warm_start=True, db_path=args.db), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
