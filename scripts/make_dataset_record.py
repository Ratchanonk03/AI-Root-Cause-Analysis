"""Create pending evaluation records from one XML or parsed JSON report."""

import argparse
from copy import deepcopy
import json
from pathlib import Path
from typing import Any

from parser.models.test_case import TestCase
from parser.models.test_report import TestReport
from parser.ranorex_log_parser import RanorexLogParser

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_TEMPLATE = PROJECT_ROOT / "templates" / "dataset_template.json"


def load_dataset_template(template_path: Path) -> dict[str, Any]:
    """Load a dataset record template.

    Args:
        template_path (Path): Path to a JSON template.

    Returns:
        dict[str, Any]: Template with the required record sections.

    Raises:
        ValueError: The template is invalid or missing required fields.
    """
    try:
        template = json.loads(template_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as error:
        raise ValueError(f"Cannot load dataset template: {template_path}") from error

    required_sections = ("inputs", "expectations", "tags", "source")
    if not isinstance(template, dict) or any(
        not isinstance(template.get(section), dict) for section in required_sections
    ):
        raise ValueError(f"Invalid dataset template: {template_path}")

    required_fields = {
        "inputs": ("target_testcase",),
        "expectations": (
            "root_cause_type",
            "root_cause_description",
            "evidence_list",
        ),
        "tags": (
            "status",
            "difficulty",
            "root_cause_type",
            "report_type",
            "report_run_id",
            "report_name",
            "test_case_id",
            "test_case_run_id",
            "test_case_name",
            "app_name",
            "app_version",
        ),
    }
    for section, fields in required_fields.items():
        if any(field not in template[section] for field in fields):
            raise ValueError(f"Invalid dataset template: {template_path}")
    document = template["source"].get("document")
    if not isinstance(document, dict) or "doc_uri" not in document:
        raise ValueError(f"Invalid dataset template: {template_path}")
    return template


def build_dataset_record(
    report: TestReport,
    test_case: TestCase,
    report_path: Path,
    app_name: str,
    app_version: str,
    template: dict[str, Any],
) -> dict[str, Any]:
    """Build one pending record while retaining review placeholders.

    Args:
        report (TestReport): Parsed source report.
        test_case (TestCase): Failed test case to record.
        report_path (Path): Path to the source XML or parsed JSON report.
        app_name (str): Application name tag value.
        app_version (str): Application version tag value.
        template (dict[str, Any]): Validated record template.

    Returns:
        dict[str, Any]: Dataset record for the failed test case.
    """
    record = deepcopy(template)
    record["inputs"]["target_testcase"] = test_case.to_dict()
    record["tags"].update(
        status="PENDING",
        report_run_id=str(report.id),
        report_name=report.name,
        test_case_id=str(test_case.id),
        test_case_run_id=str(test_case.run_id),
        test_case_name=test_case.name,
        app_name=app_name,
        app_version=app_version,
    )
    record["source"]["document"]["doc_uri"] = report_path.as_posix()
    return record


def generate_dataset_records(
    report_path: Path,
    output_path: Path,
    app_name: str,
    app_version: str,
    template_path: Path,
) -> list[dict[str, Any]]:
    """Generate pending dataset records from one report file.
    Args:
        report_path (Path): Parsed JSON or Ranorex .rxlog.data file.
        output_path (Path): Destination for the dataset record list.
        app_name (str): Application name tag value.
        app_version (str): Application version tag value.
        template_path (Path): JSON record template to load.
    Returns:
        list[dict[str, Any]]: Generated pending records.
    Raises:
        FileExistsError: The dataset output or XML sidecar already exists.
        OSError: An input cannot be read or an output cannot be written.
        ValueError: The template, report path, or report content is invalid.
    """
    if not report_path.is_file():
        raise ValueError(f"Expected a report file: {report_path}")

    filename = report_path.name.lower()
    is_json = filename.endswith(".json")
    if not is_json and not filename.endswith(".rxlog.data"):
        raise ValueError("Expected a .json or .rxlog.data report file.")

    if output_path.exists():
        raise FileExistsError(
            f"Dataset output already exists: {output_path}"
        )

    template = load_dataset_template(template_path)
    parsed_path = None

    if is_json:
        try:
            data = json.loads(report_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, UnicodeError) as error:
            raise ValueError(
                f"Invalid parsed report JSON: {report_path}"
            ) from error

        if (
            not isinstance(data, dict)
            or data.get("type") != "report"
            or not isinstance(data.get("testcases"), list)
            or any(
                not isinstance(test_case, dict)
                for test_case in data["testcases"]
            )
        ):
            raise ValueError(
                f"Expected a parsed report object: {report_path}"
            )

        try:
            report = TestReport.from_dict(data)
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise ValueError(
                f"Invalid parsed report content: {report_path}"
            ) from error
    else:
        parsed_path = report_path.with_name(
            f"{report_path.name[:-len('.rxlog.data')]}.json"
        )
        if parsed_path.exists():
            raise FileExistsError(
                f"Parsed report JSON already exists: {parsed_path}"
            )
        if parsed_path.resolve() == output_path.resolve():
            raise ValueError(
                "Dataset output must differ from the parsed report JSON."
            )

        report = RanorexLogParser().parse_xml_report(report_path)

    records = [
        build_dataset_record(
            report=report,
            test_case=test_case,
            report_path=report_path,
            app_name=app_name,
            app_version=app_version,
            template=template,
        )
        for test_case in report.get_testcases("failed")
    ]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    if parsed_path is not None:
        with parsed_path.open("x", encoding="utf-8") as parsed_file:
            parsed_file.write(report.to_json())

    with output_path.open("x", encoding="utf-8") as output_file:
        json.dump(records, output_file, indent=2)

    return records


def main(argv: list[str] | None = None) -> int:
    """Run the dataset record generator.

    Args:
        argv (list[str] | None, optional): Command arguments. Defaults to None.

    Returns:
        int: Zero when records are generated successfully.
    """
    argument_parser = argparse.ArgumentParser(
        description=__doc__,
        allow_abbrev=False,
    )
    argument_parser.add_argument(
        "--in",
        "-i",
        dest="report_path",
        required=True,
        type=Path,
        help="Path to one .json or .rxlog.data report file.",
    )
    argument_parser.add_argument(
        "--out",
        "-o",
        dest="output",
        required=True,
        type=Path,
        help="New dataset-records JSON file; must not already exist.",
    )
    argument_parser.add_argument(
        "--app",
        "-a",
        dest="app_name",
        required=True,
        help="Application name stored in each record.",
    )
    argument_parser.add_argument(
        "--app-version",
        "-v",
        required=True,
        help="Application version stored in each record.",
    )
    argument_parser.add_argument(
        "--template",
        "-t",
        type=Path,
        default=DEFAULT_TEMPLATE,
        help="Record template. Default: templates/dataset_template.json.",
    )
    arguments = argument_parser.parse_args(argv)

    records = generate_dataset_records(
        report_path=arguments.report_path,
        output_path=arguments.output,
        app_name=arguments.app_name,
        app_version=arguments.app_version,
        template_path=arguments.template,
    )

    print(f"Generated {len(records)} pending records at {arguments.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
