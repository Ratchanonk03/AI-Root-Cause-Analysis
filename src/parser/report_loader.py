"""Load a Ranorex report from a file or lookup directory."""

from pathlib import Path

from parser.models.test_report import TestReport
from parser.ranorex_log_parser import RanorexLogParser


XML_REPORT_SUFFIXES = (".xml", ".rxlog", ".rxlog.data")


def load_report(
    report_path: Path,
    *,
    report_name: str | None = None,
    report_id: str | None = None,
) -> tuple[Path, TestReport]:
    """Locate and load one report.

    Args:
        report_path (Path): Report file or directory to search.
        report_name (str | None, optional): JSON report filename stem
            required for directory lookup. Defaults to None.
        report_id (str | None, optional): Required report execution ID.
            Defaults to None.
    Returns:
        tuple[Path, TestReport]: Absolute source path and parsed report.
    Raises:
        OSError: The path is missing or a report cannot be read.
        ValueError: The format, selection, or report identity is invalid.
    """
    report_path = report_path.expanduser().resolve(strict=True)

    if report_path.is_dir():
        if report_name is None or not report_name.strip():
            raise ValueError(
                "report_name is required for directory lookup."
            )

        candidates = sorted(report_path.rglob(f"{report_name}.json"))
        parsed = [
            path for path in candidates if "parsed" in path.parts
        ]
        matches = [
            (path, TestReport.from_json(path))
            for path in (parsed or candidates)
        ]
        if report_id is not None:
            matches = [
                (path, report)
                for path, report in matches
                if str(report.id) == str(report_id)
            ]

        if len(matches) != 1:
            raise ValueError(
                f"Expected exactly one report for '{report_name}' "
                f"(ID: {report_id}), but found {len(matches)} "
                f"in '{report_path}'. "
                f"Matching files: "
                f"{[str(path) for path, _ in matches]}"
            )

        return matches[0]

    if not report_path.is_file():
        raise ValueError(
            "report_path must point to a file or directory."
        )

    if report_path.suffix.lower() == ".json":
        report = TestReport.from_json(report_path)
    elif report_path.name.lower().endswith(XML_REPORT_SUFFIXES):
        report = RanorexLogParser().parse_xml_report(report_path)
        if not report.name:
            report.name = report_path.stem
    else:
        raise ValueError(
            "Expected a JSON or XML report: "
            ".json, .xml, .rxlog, or .rxlog.data."
        )

    if report_id is not None and str(report.id) != str(report_id):
        raise ValueError(
            f"Report ID mismatch: expected {report_id!r}, "
            f"found {report.id!r}."
        )

    return report_path, report
