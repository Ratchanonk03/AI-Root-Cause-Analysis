"""Verify report discovery and parsing using local report files."""

import json
from pathlib import Path

import pytest

from parser.models.test_report import TestReport as ReportModel
from parser.report_loader import load_report


REPORT_XML = """<?xml version="1.0" encoding="utf-8"?>
<report>
  <activity rid="report-run" type="test-suite" result="Failed">
    <activity rid="case-run" type="test-case" result="Failed"
              testcontainerid="case-id" displayName="My Test">
      <activity rid="module-run" type="test-module" result="Failed"
                moduleid="module-id" displayName="Failed Module" />
    </activity>
  </activity>
</report>
"""


@pytest.fixture
def write_report():
    """Provide a writer for minimal JSON reports.

    Returns:
        Callable: Writer accepting a path and report execution ID.
    """
    def write(path: Path, report_id: str = "report-run") -> Path:
        """Write a JSON report with a known identity.

        Args:
            path (Path): Destination report path.
            report_id (str, optional): Report execution ID.
                Defaults to "report-run".
        Returns:
            Path: Written report path.
        """
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps({"id": report_id, "name": "report"}),
            encoding="utf-8",
        )
        return path

    return write


@pytest.mark.parametrize(
    "filename",
    ["report.xml", "report.rxlog", "report.rxlog.data", "REPORT.XML"],
)
def test_xml_loading_preserves_identities(tmp_path, filename):
    path = tmp_path / filename
    path.write_text(REPORT_XML, encoding="utf-8")

    resolved, report = load_report(path, report_id="report-run")

    assert resolved == path.resolve()
    assert report.name == path.name.split(".", 1)[0]
    assert report.id == "report-run"
    assert report.testcases[0].run_id == "case-run"
    assert report.testcases[0].modules[0].run_id == "module-run"


def test_json_loading_validates_report_identity(tmp_path, write_report):
    path = write_report(tmp_path / "report.json")

    resolved, report = load_report(path, report_id="report-run")

    assert resolved == path.resolve()
    assert report.id == "report-run"


@pytest.mark.parametrize("report_format", ["json", "xml"])
def test_file_loading_rejects_wrong_report_id(
    tmp_path, write_report, report_format
):
    path = tmp_path / f"report.{report_format}"
    if report_format == "json":
        write_report(path)
    else:
        path.write_text(REPORT_XML, encoding="utf-8")

    with pytest.raises(ValueError, match="Report ID mismatch"):
        load_report(path, report_id="other-run")


def test_missing_file_fails_before_parsing(tmp_path, mocker):
    parse = mocker.spy(ReportModel, "from_json")

    with pytest.raises(FileNotFoundError):
        load_report(tmp_path / "missing.json")

    parse.assert_not_called()


def test_unsupported_file_format_is_rejected(tmp_path):
    path = tmp_path / "report.txt"
    path.write_text("{}", encoding="utf-8")

    with pytest.raises(ValueError, match="Expected a JSON or XML report"):
        load_report(path)


def test_invalid_xml_is_rejected(tmp_path):
    path = tmp_path / "report.xml"
    path.write_text("<report />", encoding="utf-8")

    with pytest.raises(ValueError, match="No 'activity'"):
        load_report(path)


@pytest.mark.parametrize("name", [None, "", " "])
def test_directory_requires_report_name(tmp_path, name):
    with pytest.raises(ValueError, match="report_name is required"):
        load_report(tmp_path, report_name=name)


def test_directory_prefers_parsed_copy(tmp_path, write_report, mocker):
    write_report(tmp_path / "failed" / "report.json")
    expected = write_report(tmp_path / "parsed" / "report.json")
    parse = mocker.spy(ReportModel, "from_json")

    path, report = load_report(tmp_path, report_name="report")

    assert path == expected
    assert report.id == "report-run"
    parse.assert_called_once_with(expected)


def test_directory_matches_id_without_parsing_selected_report_again(
    tmp_path, write_report, mocker
):
    first = write_report(tmp_path / "parsed" / "first" / "report.json")
    expected = write_report(
        tmp_path / "parsed" / "second" / "report.json", "selected-run"
    )
    parse = mocker.spy(ReportModel, "from_json")

    path, report = load_report(
        tmp_path, report_name="report", report_id="selected-run"
    )

    assert path == expected
    assert report.id == "selected-run"
    assert [call.args[0] for call in parse.call_args_list] == [
        first,
        expected,
    ]


@pytest.mark.parametrize("count", [0, 2])
def test_directory_rejects_missing_or_ambiguous_reports(
    tmp_path, write_report, count
):
    for index in range(count):
        write_report(tmp_path / str(index) / "report.json")

    with pytest.raises(ValueError, match=f"but found {count}"):
        load_report(tmp_path, report_name="report")


def test_directory_does_not_fall_back_from_parsed_copies(
    tmp_path, write_report
):
    write_report(tmp_path / "failed" / "report.json", "wanted-run")
    write_report(tmp_path / "parsed" / "report.json", "other-run")

    with pytest.raises(ValueError, match="but found 0"):
        load_report(
            tmp_path, report_name="report", report_id="wanted-run"
        )
