"""Run the investigation CLI with Azure DevOps served from local mock data.

Options not listed here are forwarded unchanged to scripts.run_graph.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOCK_DATA = PROJECT_ROOT / "mock" / "azure_dev_ops"


def main(argv: list[str] | None = None) -> int:
    """Patch the Azure DevOps adapter and delegate to scripts.run_graph.

    Args:
        argv (list[str] | None, optional): Command arguments. Defaults to
            None, which uses the process arguments.
    Returns:
        int: Exit code from scripts.run_graph.
    Raises:
        SystemExit: Argument parsing fails or help is requested.
    """
    parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
        add_help=False,
    )
    parser.add_argument(
        "--mock-data",
        type=Path,
        default=DEFAULT_MOCK_DATA,
        help=(
            "Directory with work_items.json and repository/. "
            "Default: mock/azure_dev_ops."
        ),
    )
    args, remaining = parser.parse_known_args(argv)
    if not args.mock_data.is_dir():
        parser.error(f"--mock-data is not a directory: {args.mock_data}")

    # base_model reads Azure settings at import time, so load .env before
    # the patch imports graphs.runner.
    load_dotenv(PROJECT_ROOT / ".env")

    from scripts import run_graph
    from scripts.mock_azure_dev_ops import mock_azure_dev_ops

    with mock_azure_dev_ops(args.mock_data.resolve()):
        return run_graph.main(remaining)


if __name__ == "__main__":
    sys.exit(main())
