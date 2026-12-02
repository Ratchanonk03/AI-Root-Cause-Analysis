import json
from pathlib import Path

import pytest

from parser.models.enums import Result
from parser.models.test_case import TestCase as CaseModel
from parser.models.test_report import TestReport as ReportModel
from scripts import make_dataset_record


TEMPLATE_PATH = (
    Path(__file__).resolve().parents[2] / "templates" / "dataset_template.json"
)


@pytest.mark.parametrize("extension", [".rxlog.data", ".json", ".JSON"])
def test_generates_pending_records_from_failed_cases(
    mocker, tmp_path, extension
):
    report = ReportModel()
    report.name = "SampleApp_Test"
    report.id = "report-run"
    report.testcases = []
    for name, result in (("failed-a", Result.FAILED), ("passed", Result.SUCCESS)):
        test_case = CaseModel()
        test_case.name = name
        test_case.id = f"id-{name}"
        test_case.run_id = f"run-{name}"
        test_case.result = result
        report.testcases.append(test_case)

    reports_dir = tmp_path / "reports"
    reports_dir.mkdir()
    report_path = reports_dir / f"SampleApp_Test{extension}"
    source_content = report.to_json() if extension.lower() == ".json" else "fixture"
    report_path.write_text(source_content, encoding="utf-8")
    parse_xml = mocker.patch.object(
        make_dataset_record.RanorexLogParser,
        "parse_xml_report",
        return_value=report,
    )
    output_path = tmp_path / "dataset_records.json"

    records = make_dataset_record.generate_dataset_records(
        report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
    )

    assert len(records) == 1
    assert json.loads(output_path.read_text(encoding="utf-8")) == records
    assert report_path.read_text(encoding="utf-8") == source_content
    if extension == ".rxlog.data":
        assert json.loads(
            (reports_dir / "SampleApp_Test.json").read_text(encoding="utf-8")
        ) == report.to_dict()
        parse_xml.assert_called_once_with(report_path)
    else:
        parse_xml.assert_not_called()
        assert sorted(reports_dir.iterdir()) == [report_path]
    assert records[0]["inputs"]["target_testcase"]["run_id"] == "run-failed-a"
    assert records[0]["tags"]["report_run_id"] == "report-run"
    assert records[0]["tags"]["app_name"] == "SampleApp"
    assert records[0]["tags"]["app_version"] == "2.4.1"
    assert records[0]["tags"]["status"] == "PENDING"
    assert records[0]["tags"]["difficulty"] == (
        "# one of {EASY, MEDIUM, HARD, EDGE_CASE} #"
    )
    assert records[0]["expectations"]["root_cause_type"].startswith("# one of")
    assert "analysis_item" not in records[0]["expectations"]
    assert records[0]["source"]["document"]["doc_uri"] == report_path.as_posix()

    with pytest.raises(FileExistsError, match="Dataset output already exists"):
        make_dataset_record.generate_dataset_records(
            report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
        )

    assert json.loads(output_path.read_text(encoding="utf-8")) == records


@pytest.mark.parametrize("input_kind", ["directory", "missing", "unsupported"])
def test_rejects_invalid_report_paths(tmp_path, input_kind):
    report_path = tmp_path / "report.txt"
    if input_kind == "directory":
        report_path.mkdir()
    elif input_kind == "unsupported":
        report_path.write_text("fixture", encoding="utf-8")
    output_path = tmp_path / "output" / "records.json"

    with pytest.raises(ValueError, match="Expected a"):
        make_dataset_record.generate_dataset_records(
            report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
        )

    assert not output_path.parent.exists()


@pytest.mark.parametrize(
    "content",
    [
        b"{",
        b"\xff",
        b"[]",
        b"{}",
        b'{"type": "report", "testcases": {}}',
        b'{"type": "report", "testcases": [null]}',
        b'{"type": "report", "testcases": [{"modules": null}]}',
        b'{"type": "report", "testcases": [{"result": "invalid"}]}',
    ],
)
def test_rejects_invalid_json_reports_without_writing(tmp_path, content):
    report_path = tmp_path / "report.json"
    report_path.write_bytes(content)
    output_path = tmp_path / "output" / "records.json"

    with pytest.raises(ValueError, match="parsed report"):
        make_dataset_record.generate_dataset_records(
            report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
        )

    assert not output_path.parent.exists()
    assert report_path.read_bytes() == content


def test_report_without_failed_cases_writes_empty_list(tmp_path):
    report_path = tmp_path / "report.json"
    report_path.write_text(ReportModel().to_json(), encoding="utf-8")
    output_path = tmp_path / "output" / "records.json"

    records = make_dataset_record.generate_dataset_records(
        report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
    )

    assert records == []
    assert json.loads(output_path.read_text(encoding="utf-8")) == []


def test_existing_xml_sidecar_is_preserved(mocker, tmp_path):
    report_path = tmp_path / "report.rxlog.data"
    report_path.write_text("fixture", encoding="utf-8")
    parsed_path = tmp_path / "report.json"
    parsed_path.write_text("existing", encoding="utf-8")
    output_path = tmp_path / "records.json"
    parse_xml = mocker.patch.object(
        make_dataset_record.RanorexLogParser, "parse_xml_report"
    )

    with pytest.raises(FileExistsError, match="Parsed report JSON already exists"):
        make_dataset_record.generate_dataset_records(
            report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
        )

    assert parsed_path.read_text(encoding="utf-8") == "existing"
    assert not output_path.exists()
    parse_xml.assert_not_called()


def test_dataset_output_cannot_be_xml_sidecar(tmp_path):
    report_path = tmp_path / "report.rxlog.data"
    report_path.write_text("fixture", encoding="utf-8")
    output_path = tmp_path / "report.json"

    with pytest.raises(ValueError, match="must differ"):
        make_dataset_record.generate_dataset_records(
            report_path, output_path, "SampleApp", "2.4.1", TEMPLATE_PATH
        )

    assert not output_path.exists()


def test_cli_forwards_single_report_path(mocker, tmp_path, capsys):
    report_path = tmp_path / "report.json"
    output_path = tmp_path / "records.json"
    generate = mocker.patch.object(
        make_dataset_record, "generate_dataset_records", return_value=[{}]
    )

    result = make_dataset_record.main(
        [
            "--in", str(report_path),
            "--out", str(output_path),
            "--app", "SampleApp",
            "--app-version", "2.4.1",
            "--template", str(TEMPLATE_PATH),
        ]
    )

    assert result == 0
    generate.assert_called_once_with(
        report_path=report_path,
        output_path=output_path,
        app_name="SampleApp",
        app_version="2.4.1",
        template_path=TEMPLATE_PATH,
    )
    assert "Generated 1 pending records" in capsys.readouterr().out


def test_cli_short_options_and_default_template(mocker, tmp_path):
    report_path = tmp_path / "report.json"
    output_path = tmp_path / "records.json"
    generate = mocker.patch.object(
        make_dataset_record, "generate_dataset_records", return_value=[]
    )

    result = make_dataset_record.main(
        [
            "-i", str(report_path),
            "-o", str(output_path),
            "-a", "SampleApp",
            "-v", "2.4.1",
        ]
    )

    assert result == 0
    assert generate.call_args.kwargs["template_path"] == TEMPLATE_PATH
    assert TEMPLATE_PATH.is_file()


@pytest.mark.parametrize(
    "retired",
    [
        ["--report-path", "report.json"],
        ["--output", "records.json"],
        ["--app-name", "SampleApp"],
        ["--app-v", "2.4.1"],
    ],
)
def test_cli_rejects_retired_and_abbreviated_options(mocker, retired):
    generate = mocker.patch.object(make_dataset_record, "generate_dataset_records")

    with pytest.raises(SystemExit):
        make_dataset_record.main(
            ["-i", "report.json", "-o", "records.json", "-a", "A", "-v", "1", *retired]
        )

    generate.assert_not_called()


def test_invalid_template_is_rejected(tmp_path):
    template_path = tmp_path / "invalid.json"
    template_path.write_text('{"inputs": {}}', encoding="utf-8")

    with pytest.raises(ValueError, match="Invalid dataset template"):
        make_dataset_record.load_dataset_template(template_path)
