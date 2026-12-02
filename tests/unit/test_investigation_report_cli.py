"""Verify report command arguments, output files, and exit codes."""

import json

import pytest

from scripts import generate_investigation_report as cli


def _source(tmp_path, payload=None):
    source = tmp_path / "input.json"
    source.write_text(
        json.dumps(
            payload
            if payload is not None
            else {"type": "UNKNOWN", "description": "Saved conclusion"}
        ),
        encoding="utf-8",
    )
    return source


def test_json_command_writes_standalone_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda *args, **kwargs: None)
    source = _source(tmp_path)
    output = tmp_path / "nested" / "report.html"
    assert cli.main(["--json", str(source), "--out", str(output)]) == 0
    document = output.read_text(encoding="utf-8")
    assert "Saved conclusion" in document
    assert "<style>" in document
    assert not list(output.parent.glob("*.tmp"))


def test_partial_batch_writes_report_and_returns_failure(tmp_path):
    source = _source(
        tmp_path, [{"type": "UNKNOWN", "description": "Valid"}, 4]
    )
    output = tmp_path / "report.html"
    assert cli.main(["--json", str(source), "--out", str(output)]) == 1
    document = output.read_text(encoding="utf-8")
    assert "Valid" in document and "Expected a case object" in document


def test_filter_includes_only_requested_cases(tmp_path):
    source = _source(
        tmp_path,
        [
            {
                "case_id": "first",
                "root_cause": {"type": "UNKNOWN", "description": "Keep me"},
            },
            {
                "case_id": "second",
                "root_cause": {"type": "UNKNOWN", "description": "Skip me"},
            },
        ],
    )
    output = tmp_path / "report.html"
    assert (
        cli.main(
            [
                "--json",
                str(source),
                "--case-id",
                "first",
                "--out",
                str(output),
            ]
        )
        == 0
    )
    document = output.read_text(encoding="utf-8")
    assert "Keep me" in document and "Skip me" not in document


def test_unknown_filter_preserves_existing_output(tmp_path, capsys):
    source = _source(tmp_path)
    output = tmp_path / "report.html"
    output.write_text("Previous report")
    assert (
        cli.main(
            [
                "--json",
                str(source),
                "--case-id",
                "missing",
                "--out",
                str(output),
            ]
        )
        == 1
    )
    assert output.read_text() == "Previous report"
    assert "Available case IDs: case-1" in capsys.readouterr().err


@pytest.mark.parametrize(
    "arguments",
    [
        ["--json", "input.json", "--host", "https://example.com"],
        ["--json", "input.json", "--databricks-run", "a" * 32],
    ],
)
def test_invalid_argument_combinations_fail(tmp_path, arguments):
    with pytest.raises(SystemExit) as error:
        cli.main([*arguments, "--out", str(tmp_path / "report.html")])
    assert error.value.code == 2


def test_input_cannot_be_overwritten(tmp_path):
    source = _source(tmp_path)
    with pytest.raises(SystemExit) as error:
        cli.main(["--json", str(source), "--out", str(source)])
    assert error.value.code == 2
    assert "Saved conclusion" in source.read_text()


def test_databricks_arguments_are_forwarded(tmp_path, monkeypatch):
    calls = []
    monkeypatch.setattr(
        cli,
        "load_databricks_cases",
        lambda reference, **kwargs: calls.append((reference, kwargs)) or [],
    )
    assert (
        cli.main(
            [
                "--databricks-run",
                "a" * 32,
                "--host",
                "https://example.com",
                "--out",
                str(tmp_path / "report.html"),
            ]
        )
        == 0
    )
    assert calls == [("a" * 32, {"host": "https://example.com"})]


def test_failed_atomic_replace_preserves_output_and_removes_temporary(
    tmp_path, monkeypatch
):
    source = _source(tmp_path)
    output = tmp_path / "report.html"
    output.write_text("Previous report")

    def fail_replace(*args):
        raise OSError("Output locked")

    monkeypatch.setattr(cli.os, "replace", fail_replace)
    assert cli.main(["--json", str(source), "--out", str(output)]) == 1
    assert output.read_text() == "Previous report"
    assert sorted(path.name for path in tmp_path.iterdir()) == [
        "input.json",
        "report.html",
    ]


@pytest.mark.parametrize("retired", ["--output", "--outp"])
def test_retired_and_abbreviated_output_options_are_rejected(tmp_path, retired):
    source = _source(tmp_path)

    with pytest.raises(SystemExit) as error:
        cli.main(["--json", str(source), retired, str(tmp_path / "r.html")])

    assert error.value.code == 2


def test_short_output_option_writes_report(tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_dotenv", lambda *args, **kwargs: None)
    source = _source(tmp_path)
    output = tmp_path / "report.html"

    assert cli.main(["--json", str(source), "-o", str(output)]) == 0
    assert output.is_file()
