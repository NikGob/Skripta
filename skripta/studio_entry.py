"""Console entry points for the desktop backend and the MCP server.

Both work both from an editable source checkout and from an installed wheel
(``skripta-api`` and ``skripta-mcp``).
"""

from __future__ import annotations

import argparse
import importlib
import sys
from typing import Any

from . import config


def _import_backend_module(name: str) -> Any:
    try:
        return importlib.import_module(f"skripta.studio_backend.{name}")
    except ModuleNotFoundError:
        cand = config.PROJECT_ROOT / "desktop_app" / "backend"
        if not (cand / f"{name}.py").exists():
            raise SystemExit(f"Studio backend module '{name}' could not be located.")
        if str(cand) not in sys.path:
            sys.path.insert(0, str(cand))
        return importlib.import_module(name)


def run_api(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="skripta-api", description="Start the local Skripta backend.")
    parser.add_argument("--host", default=config.DEFAULT_STUDIO_HOST)
    parser.add_argument("--port", type=int, default=None, help=f"default: $SKRIPTA_PORT or {config.DEFAULT_STUDIO_PORT}")
    args = parser.parse_args(argv)
    api_server = _import_backend_module("api_server")
    api_server.run(host=args.host, port=args.port)


def run_mcp() -> None:
    mcp_server = _import_backend_module("mcp_server")
    mcp_server.main()
