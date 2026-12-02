"""Generate standalone HTML from JSON analyses or a Databricks run."""

import argparse
import os
import sys
import tempfile
from pathlib import Path

from dotenv import load_dotenv

from reporting import (
    AnalysisReportCase,
    load_databricks_cases,
    load_json_cases,
    render_investigation_report,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument(
        "--json", type=Path, help="Saved object or list of cases."
    )
    source.add_argument(
        "--databricks-run", help="Evaluation-run URL or run ID."
    )
    parser.add_argument("--host", help="Databricks HTTPS host for a run ID.")
    parser.add_argument(
        "--out",
        "-o",
        dest="output",
        type=Path,
        required=True,
        help="HTML file to write; must differ from the input.",
    )
    parser.add_argument(
        "--case-id",
        action="append",
        dest="case_ids",
        help="Include only this case; repeat for several. Default: all.",
    )
    parser.add_argument(
        "--title",
        default="Root Cause Investigation",
        help="Page title. Default: Root Cause Investigation.",
    )
    return parser


def _validate_arguments(
    parser: argparse.ArgumentParser, args: argparse.Namespace
) -> None:
    if args.host is not None and args.databricks_run is None:
        parser.error("--host requires --databricks-run")
    if args.json is not None and args.json.resolve() == args.output.resolve():
        parser.error("The output must differ from the JSON input.")


def _select_cases(
    cases: list[AnalysisReportCase],
    case_ids: list[str] | None,
) -> list[AnalysisReportCase]:
    if not case_ids:
        return cases
    requested = set(case_ids)
    available = {case.case_id for case in cases}
    missing = requested - available
    if missing:
        raise ValueError(
            f"Unknown case IDs: {', '.join(sorted(missing))}. "
            f"Available case IDs: {', '.join(sorted(available)) or '(none)'}"
        )
    return [case for case in cases if case.case_id in requested]


def _write_report(output_path: Path, document: str) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=output_path.parent,
            prefix=f".{output_path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(document)
        os.replace(temporary_path, output_path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main(argv: list[str] | None = None) -> int:
    """Generate an HTML report from recorded analysis output.

    Args:
        argv (list[str] | None, optional): CLI arguments.
            Defaults to None.
    Returns:
        int: Zero on success, one on loading or case errors, or two for
            invalid arguments.
    """
    parser = _build_parser()
    args = parser.parse_args(argv)
    _validate_arguments(parser, args)
    load_dotenv(PROJECT_ROOT / ".env", override=False)
    try:
        if args.json is not None:
            cases = load_json_cases(args.json)
        else:
            cases = load_databricks_cases(args.databricks_run, host=args.host)
        cases = _select_cases(cases, args.case_ids)
        document = render_investigation_report(cases, title=args.title)
        _write_report(args.output, document)
    except Exception as error:
        print(f"Report generation failed: {error}", file=sys.stderr)
        return 1
    print(f"Report written to {args.output}")
    return 1 if any(case.error is not None for case in cases) else 0


if __name__ == "__main__":
    raise SystemExit(main())
