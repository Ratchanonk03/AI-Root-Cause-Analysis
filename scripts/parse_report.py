"""Parse one Ranorex XML report into JSON."""

import argparse
from pathlib import Path
import sys

from parser.models.test_report import TestReport
from parser.ranorex_log_parser import RanorexLogParser


def parse_report(xml_path: Path) -> TestReport:
    """Parse one Ranorex XML report.
    Args:
        xml_path (Path): Path to a .xml, .rxlog, or .rxlog.data file.
    Returns:
        TestReport: Parsed report.
    Raises:
        OSError: The report cannot be read.
        ValueError: The path or report content is invalid.
    """
    if not xml_path.is_file():
        raise ValueError(f"Expected a report file: {xml_path}")

    if not xml_path.name.lower().endswith(
        (".xml", ".rxlog", ".rxlog.data")
    ):
        raise ValueError(
            "Expected a .xml, .rxlog, or .rxlog.data file."
        )

    report = RanorexLogParser().parse_xml_report(xml_path)
    if not report.name:
        report.name = xml_path.stem

    return report


def main(argv: list[str] | None = None) -> int:
    """Parse a report and print or save its JSON.
    Args:
        argv (list[str] | None, optional): Command arguments.
            Defaults to None, which uses process arguments.
    Returns:
        int: Zero on success, one on failure, or 130 if interrupted.
    Raises:
        SystemExit: Help is requested or arguments are invalid.
    """
    argument_parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
    )
    argument_parser.add_argument(
        "--in",
        "-i",
        dest="input",
        type=Path,
        required=True,
        help="Path to one XML report, usually a .rxlog.data file.",
    )
    argument_parser.add_argument(
        "--out",
        "-o",
        type=Path,
        help="Save JSON to a new file instead of printing it.",
    )
    args = argument_parser.parse_args(argv)

    try:
        report = parse_report(args.input)
        report_json = report.to_json(indent=2)

        if args.out is None:
            print(report_json)
        else:
            with args.out.open("x", encoding="utf-8") as output_file:
                output_file.write(report_json + "\n")

        return 0
    except KeyboardInterrupt:
        print("Parsing interrupted.", file=sys.stderr)
        return 130
    except (OSError, ValueError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
