"""Verify CLI boundaries and Just argument forwarding."""

import asyncio
import builtins
import copy
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from azure_dev_ops_helpers import make_application

from config import InvestigationConfig
from graphs.runner import (
    TestCaseSelector as CaseSelector,
)
from parser.models.enums import Result
from parser.models.test_report import TestReport as ReportModel
from scripts import run_graph as cli


@pytest.fixture
def command(mocker, monkeypatch):
    """Replace graph execution while keeping the real CLI boundary.

    Args:
        mocker (Any): Pytest mock fixture.
        monkeypatch (Any): Pytest environment and module fixture.
    Returns:
        SimpleNamespace: Mocked execution and environment loader.
    """
    mocker.patch(
        "config.ApplicationConfig.from_yaml",
        side_effect=lambda *args, context_key, **kwargs: make_application(
            context_key=context_key
        ),
    )
    for name in cli.REQUIRED_ENVIRONMENT_VARIABLES:
        monkeypatch.setenv(name, "test-value")
    monkeypatch.delenv("AI_RCA_ENABLE_TRACING", raising=False)
    load_environment = mocker.patch.object(cli, "load_dotenv")
    result = SimpleNamespace(
        model_dump_json=lambda indent: json.dumps({"description": "Cause"}),
        model_dump=lambda mode: {"description": "Cause"},
    )
    run = AsyncMock(return_value=SimpleNamespace(result=result))
    monkeypatch.setitem(
        sys.modules,
        "graphs.runner",
        SimpleNamespace(
            execute_investigation=run,
            InvestigationConfig=InvestigationConfig,
            TestCaseSelector=CaseSelector,
        ),
    )
    return SimpleNamespace(run=run, load_environment=load_environment)


@pytest.mark.parametrize("context_key", [None, "app"])
def test_cli_forwards_arguments_and_prints_only_json(
    command, capsys, context_key
):
    async def investigate(*args, **kwargs):
        """Emit setup output before returning the diagnosis.

        Args:
            *args (Any): Runner arguments.
            **kwargs (Any): Runner settings.
        Returns:
            SimpleNamespace: Completed diagnosis wrapper.
        """
        print("Preparing report index")
        return command.run.return_value

    command.run.side_effect = investigate
    arguments = [
        "--report-xml",
        "folder with spaces/report.rxlog.data",
        "--testcase",
        "My Test",
    ]
    if context_key is not None:
        arguments.extend(["--context-key", context_key])

    assert cli.main(arguments) == 0

    command.run.assert_awaited_once_with(
        Path("folder with spaces/report.rxlog.data"),
        CaseSelector(name="My Test"),
        settings=InvestigationConfig(
            application=make_application(context_key=context_key)
            if context_key is not None
            else None
        ),
    )
    captured = capsys.readouterr()
    assert json.loads(captured.out) == {"description": "Cause"}
    assert "Preparing report index" in captured.err


@pytest.mark.parametrize("evidence_turn_budget,max_retries", [(5, 4), (0, 0)])
def test_cli_forwards_custom_budgets(
    command, evidence_turn_budget, max_retries
):
    """Forward custom limits, including permitted zero values.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        evidence_turn_budget (int): Allowed evidence turns.
        max_retries (int): Allowed correction retries.
    """
    assert (
        cli.main(
            [
                "--report-xml",
                "report.xml",
                "--testcase",
                "Case",
                "--evidence-turn-budget",
                str(evidence_turn_budget),
                "--max-model-calls",
                "4",
                "--inspector-max-model-calls",
                "8",
                "--max-retries",
                str(max_retries),
                "--recursion-limit",
                "150",
            ]
        )
        == 0
    )

    command.run.assert_awaited_once_with(
        Path("report.xml"),
        CaseSelector(name="Case"),
        settings=InvestigationConfig(
            evidence_turn_budget=evidence_turn_budget,
            max_model_calls=4,
            inspector_max_model_calls=8,
            max_retries=max_retries,
            recursion_limit=150,
        ),
    )


@pytest.mark.parametrize(
    "flag,minimum",
    [
        ("--evidence-turn-budget", 0),
        ("--max-model-calls", 1),
        ("--inspector-max-model-calls", 1),
        ("--max-retries", 0),
        ("--recursion-limit", 1),
        ("--max-concurrency", 1),
    ],
)
@pytest.mark.parametrize("invalid", ["below_minimum", "1.5", "text"])
def test_cli_rejects_invalid_budgets(command, capsys, flag, minimum, invalid):
    """Reject invalid budgets before environment loading and execution.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        capsys (Any): Pytest output capture fixture.
        flag (str): Budget option to validate.
        minimum (int): Lowest permitted value.
        invalid (str): Invalid value or below-minimum selector.
    """
    value = str(minimum - 1) if invalid == "below_minimum" else invalid
    with pytest.raises(SystemExit) as error:
        cli.main(
            [
                "--report-xml",
                "report.xml",
                "--testcase",
                "Case",
                flag,
                value,
            ]
        )

    assert error.value.code == 2
    assert flag in capsys.readouterr().err
    command.load_environment.assert_not_called()
    command.run.assert_not_awaited()


def test_cli_loads_environment_before_importing_runner(command, monkeypatch):
    events = []
    command.load_environment.side_effect = lambda path: events.append("env")
    original_import = builtins.__import__

    def observe_import(name, *args, **kwargs):
        """Check environment setup when the runner is imported.

        Args:
            name (str): Imported module name.
            *args (Any): Import arguments.
            **kwargs (Any): Import settings.
        Returns:
            Any: Imported module.
        """
        if name == "graphs.runner":
            assert events == ["env"]
            events.append("runner")
        return original_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", observe_import)

    assert cli.main(["--report-xml", "report.xml", "--testcase", "Case"]) == 0
    assert events == ["env", "runner"]


@pytest.mark.parametrize(
    ("arguments", "exit_code"),
    [(["--help"], 0), ([], 2), (["--report_path", "report.xml"], 2)],
)
def test_cli_help_and_syntax_errors_skip_environment_and_runner(
    command, arguments, exit_code
):
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)

    assert error.value.code == exit_code
    command.load_environment.assert_not_called()
    command.run.assert_not_awaited()


@pytest.mark.parametrize(
    "arguments",
    [
        ["--report_xml", "report.xml", "--testcase", "Case"],
        [
            "--report-xml",
            "report.xml",
            "--testcase",
            "Case",
            "--context_key",
            "HPCP",
        ],
        # Abbreviations are rejected too.
        ["--report", "report.xml", "--testcase", "Case"],
    ],
)
def test_cli_rejects_underscore_flags(command, arguments, capsys):
    """Reject old CLI spellings before loading the environment.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        arguments (list[str]): Command using an underscore flag.
        capsys (Any): Pytest output capture fixture.
    """
    with pytest.raises(SystemExit) as error:
        cli.main(arguments)

    assert error.value.code == 2
    assert "error:" in capsys.readouterr().err
    command.load_environment.assert_not_called()
    command.run.assert_not_awaited()


def test_cli_reports_missing_credentials(command, monkeypatch, caplog, capsys):
    monkeypatch.delenv("AZURE_API_KEY")

    assert cli.main(["--report-xml", "report.xml", "--testcase", "Case"]) == 1

    assert "Missing environment variables: AZURE_API_KEY" in caplog.text
    assert capsys.readouterr().out == ""
    command.run.assert_not_awaited()


def test_cli_tracing_setup_failure_stops_before_investigation(
    command, mocker, caplog, capsys
):
    mocker.patch(
        "config.configure_tracing_from_env",
        side_effect=ValueError("AI_RCA_ENABLE_TRACING=true requires: X."),
    )

    assert cli.main(["--report-xml", "report.xml", "--testcase", "Case"]) == 1

    assert "AI_RCA_ENABLE_TRACING=true requires" in caplog.text
    assert capsys.readouterr().out == ""
    command.run.assert_not_awaited()


def test_cli_enables_tracing_before_investigation(command, mocker, caplog):
    configure = mocker.patch(
        "config.configure_tracing_from_env",
        return_value=True,
    )
    caplog.set_level("INFO")

    assert cli.main(["--report-xml", "report.xml", "--testcase", "Case"]) == 0

    configure.assert_called_once_with()
    assert "MLflow tracing enabled." in caplog.text
    command.run.assert_awaited_once()


@pytest.mark.parametrize("filename", ["report.json", "report.txt"])
def test_cli_retains_xml_only_input_contract(command, caplog, filename):
    assert cli.main(["--report-xml", filename, "--testcase", "Case"]) == 1

    assert "Expected an XML report" in caplog.text
    command.run.assert_not_awaited()


@pytest.mark.parametrize("failure", ["exception", "no_result", "interrupt"])
def test_cli_returns_nonzero_without_printing_a_diagnosis(
    command, mocker, capsys, failure
):
    expected_code = 1
    if failure == "exception":
        command.run.side_effect = RuntimeError("execution failed")
    elif failure == "no_result":
        command.run.return_value.result = None
    else:
        mocker.patch.object(cli.asyncio, "run", side_effect=KeyboardInterrupt)
        command.run = mocker.patch.object(
            sys.modules["graphs.runner"],
            "execute_investigation",
            new=MagicMock(return_value=None),
        )
        expected_code = 130

    assert (
        cli.main(
            [
                "--report-xml",
                "report.xml",
                "--testcase",
                "Case",
            ]
        )
        == expected_code
    )
    assert capsys.readouterr().out == ""


@pytest.mark.parametrize("with_context", [True, False])
@pytest.mark.parametrize("custom_budgets", [False, True])
@pytest.mark.parametrize(
    "testcase", [None, "", "My Test", 'Case "quoted" & $value; Ω']
)
def test_just_recipe_preserves_argument_boundaries(
    tmp_path, testcase, custom_budgets, with_context
):
    """Forward explicit recipe arguments, defaults, and empty selectors.

    Args:
        tmp_path (Path): Temporary recipe and argument-echo directory.
        testcase (str | None): Explicit selector or omitted selector.
        custom_budgets (bool): Whether to override the default limits.
    """
    just = shutil.which("just")
    if just is None:
        pytest.skip("Just is required to verify recipe forwarding.")
    project_root = Path(__file__).resolve().parents[2]
    contents = (project_root / "justfile").read_text(encoding="utf-8")
    recipe = contents.split("\n# Parse report:", 1)[0]
    executable = '"' + str(sys.executable) + '"'
    if sys.platform == "win32":
        executable = "& " + executable
    recipe = recipe.replace(
        "uv run python", executable
    ).replace("scripts.run_graph", "argument_echo")
    recipe_path = tmp_path / "justfile"
    recipe_path.write_text(recipe, encoding="utf-8")
    (tmp_path / "argument_echo.py").write_text(
        "import json\nimport sys\nprint(json.dumps(sys.argv[1:]))\n",
        encoding="utf-8",
    )
    arguments = ["--report-xml", "folder with spaces/report.rxlog.data"]
    if with_context:
        arguments.extend(["--context-key", "app context"])
    forwarded = list(arguments)
    if testcase is not None:
        arguments.extend(["--testcase", testcase])
    budgets = {
        "--max-concurrency": "5" if custom_budgets else "3",
        "--evidence-turn-budget": "0" if custom_budgets else "3",
        "--max-model-calls": "4" if custom_budgets else "2",
        "--inspector-max-model-calls": "8" if custom_budgets else "6",
        "--max-retries": "0" if custom_budgets else "3",
        "--recursion-limit": "150" if custom_budgets else "100",
    }
    if custom_budgets:
        for flag, value in budgets.items():
            arguments.extend([flag, value])

    completed = subprocess.run(
        [just, "--justfile", str(recipe_path), "run", *arguments],
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=True,
        timeout=30,
    )

    expected = forwarded + [f"--testcase={testcase or ''}"]
    for flag, value in budgets.items():
        expected.extend([flag, value])
    assert json.loads(completed.stdout) == expected


@pytest.fixture
def batch_report(mocker, navigation_report):
    """Provide four failed executions and one successful execution.

    Args:
        mocker (Any): Pytest mock fixture.
        navigation_report (ReportModel): Report with a failed case.
    Returns:
        ReportModel: Report returned by the mocked report loader.
    """
    report = ReportModel()
    for index in range(5):
        testcase = copy.deepcopy(navigation_report.testcases[0])
        testcase.name = "Repeated case"
        testcase.run_id = f"run-{index}"
        if index == 4:
            testcase.result = Result.SUCCESS
        report.testcases.append(testcase)
    mocker.patch(
        "parser.report_loader.load_report",
        return_value=(Path("resolved/report.xml"), report),
    )
    return report


@pytest.mark.parametrize("limit", [1, 2, 3])
def test_batch_overlaps_investigations_within_limit(
    command, batch_report, limit
):
    """Verify overlap, bounded concurrency, selection, and output order.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        batch_report (ReportModel): Failed and successful executions.
        limit (int): Maximum simultaneous investigations.
    """
    active = 0
    peak = 0
    completed = []
    started = asyncio.Event()

    async def investigate(path, selector, *, settings):
        """Release the first group only after reaching the requested limit.

        Args:
            path (Path): Resolved report path.
            selector (CaseSelector): Target execution ID.
            settings (InvestigationConfig): Investigation settings.
        Returns:
            SimpleNamespace: Completed diagnosis wrapper.
        """
        nonlocal active, peak
        active += 1
        peak = max(peak, active)
        if peak == limit:
            started.set()
        await started.wait()
        completed.append(selector.run_id)
        active -= 1
        return command.run.return_value

    command.run.side_effect = investigate

    async def run_batch():
        """Fail promptly if concurrent execution cannot make progress.

        Returns:
            list: Ordered batch outcomes.
        """
        return await asyncio.wait_for(
            cli._run_failed_testcases(
                Path("report.xml"),
                settings=InvestigationConfig(),
                max_concurrency=limit,
            ),
            timeout=5,
        )

    outcomes = asyncio.run(run_batch())

    assert peak == limit
    assert [outcome.testcase_run_id for outcome in outcomes] == [
        f"run-{index}" for index in range(4)
    ]
    assert all(outcome.error is None for outcome in outcomes)
    assert command.run.await_count == 4
    assert all(
        call.args[0] == Path("resolved/report.xml")
        for call in command.run.await_args_list
    )
    if limit > 1:
        assert completed[0] != "run-0"


def test_batch_cli_retains_successes_after_failure(command, batch_report, capsys):
    """Retain successful diagnoses when another execution fails.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        batch_report (ReportModel): Failed and successful executions.
        capsys (Any): Pytest output capture fixture.
    """
    async def investigate(path, selector, *, settings):
        """Fail one execution while allowing the remaining executions.

        Args:
            path (Path): Resolved report path.
            selector (CaseSelector): Target execution ID.
            settings (InvestigationConfig): Investigation settings.
        Returns:
            SimpleNamespace: Completed diagnosis wrapper.
        Raises:
            RuntimeError: The selected execution fails.
        """
        if selector.run_id == "run-1":
            raise RuntimeError("execution failed")
        return command.run.return_value

    command.run.side_effect = investigate
    assert cli.main(["--report-xml", "report.xml"]) == 1
    outcomes = json.loads(capsys.readouterr().out)
    assert len(outcomes) == 4
    assert outcomes[1]["result"] is None
    assert outcomes[1]["error"] == "RuntimeError: execution failed"
    assert all(
        outcome["result"] == {"description": "Cause"}
        for index, outcome in enumerate(outcomes)
        if index != 1
    )


@pytest.mark.parametrize("has_failed_cases", [False, True])
@pytest.mark.parametrize("selector", [[], ["--testcase", ""], ["--testcase="]])
def test_batch_cli_outputs_json(
    command, batch_report, capsys, has_failed_cases, selector
):
    """Print successful batch outcomes, including an empty batch.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        batch_report (ReportModel): Failed and successful executions.
        capsys (Any): Pytest output capture fixture.
        has_failed_cases (bool): Whether failed cases remain in the report.
        selector (list[str]): Omitted or explicitly empty test-case selector.
    """
    if not has_failed_cases:
        batch_report.testcases = batch_report.testcases[-1:]
    assert cli.main(["--report-xml", "report.xml", *selector]) == 0
    outcomes = json.loads(capsys.readouterr().out)
    assert len(outcomes) == (4 if has_failed_cases else 0)
    assert command.run.await_count == len(outcomes)


@pytest.mark.parametrize(
    "problem", ["missing_modules", "ambiguous", "no_result"]
)
def test_batch_records_unsuitable_cases(command, batch_report, capsys, problem):
    """Report case errors without losing other investigation outcomes.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        batch_report (ReportModel): Failed and successful executions.
        capsys (Any): Pytest output capture fixture.
        problem (str): Case condition preventing a diagnosis.
    """
    if problem == "missing_modules":
        batch_report.testcases[0].modules = []
    elif problem == "ambiguous":
        batch_report.testcases[0].run_id = "run-1"
    else:
        command.run.return_value.result = None

    assert cli.main(["--report-xml", "report.xml"]) == 1
    outcomes = json.loads(capsys.readouterr().out)
    assert outcomes[0]["error"] is not None
    assert outcomes[0]["result"] is None
    assert len(outcomes) == 4


@pytest.mark.parametrize("run_id", ["", "run-1"])
def test_batch_falls_back_to_unique_name(command, batch_report, run_id):
    """Use a unique name when the execution ID cannot select one case.

    Args:
        command (SimpleNamespace): Mocked CLI dependencies.
        batch_report (ReportModel): Failed and successful executions.
        run_id (str): Missing or repeated execution ID.
    """
    batch_report.testcases[0].name = "Unique name"
    batch_report.testcases[0].run_id = run_id
    batch_report.testcases[1].name = "Another unique name"
    assert cli.main(["--report-xml", "report.xml"]) == 0
    assert command.run.await_args_list[0].args[1] == CaseSelector(
        name="Unique name"
    )
