"""Verify graph evaluation without models or external services."""

import asyncio
import json
from copy import deepcopy
from functools import partial
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest
from azure_dev_ops_helpers import make_application
from config_test_helpers import patch_application, patch_dataset
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)

from data_models.root_cause.reasoning import FactItem, ReasonItem
from data_models.root_cause.root_cause_item import RootCauseItem
from evals.llm import eval_graph as evaluation
from graphs import runner
from llms.agents.code_inspector.schemas import CodeInspectorContext
from parser.models.enums import Result
from parser.models.test_case import TestCase as CaseModel
from parser.models.test_log import TestLog as LogModel
from parser.models.test_module import TestModule as ModuleModel
from parser.models.test_report import TestReport as ReportModel


@pytest.fixture
def report():
    """Provide a local report containing failed and successful modules.

    Returns:
        ReportModel: Report with one failed test case.
    """
    testcase = CaseModel()
    testcase.id = "case-id"
    testcase.run_id = "case-run"
    testcase.name = "Case"
    testcase.result = Result.FAILED
    for result in (Result.FAILED, Result.SUCCESS):
        module = ModuleModel()
        module.id = f"module-{result.value}"
        module.run_id = f"module-run-{result.value}"
        module.name = f"Module {result.value}"
        module.result = result
        testcase.modules.append(module)
    parsed = ReportModel()
    parsed.id = "report-id"
    parsed.name = "Report"
    parsed.testcases = [testcase]
    return parsed


def test_initial_state_registers_failed_modules_with_provenance(
    report, tmp_path
):
    original = deepcopy(report.to_dict())
    state = evaluation.build_initial_state(
        tmp_path / "report.json",
        report,
        report.testcases[0],
        lookup_path=tmp_path,
    )
    items = list(state.evidences.values())

    assert [item.alias for item in items] == ["E1"]
    assert state.pending_evidence_ids == [item.id for item in items]
    assert all(key == str(item.id) for key, item in state.evidences.items())
    assert json.loads(items[0].content)["testcase"]["run_id"] == "case-run"
    assert "modules" not in json.loads(items[0].content)["testcase"]
    assert (
        json.loads(items[0].content)["testcase"]["module_summary"][0]["run_id"]
        == "module-run-FAILED"
    )
    assert all(item.source.report_name == "Report" for item in items)
    assert all(item.source.testcase_run_id == "case-run" for item in items)
    assert "vector_db" not in type(state.resource).model_fields
    assert state.resource.report_path == str(
        (tmp_path / "report.json").resolve()
    )
    assert state.resource.lookup_path == str(tmp_path.resolve())
    assert report.to_dict() == original


@pytest.mark.parametrize("invalid", ["successful", "no_failed_modules"])
def test_initial_state_rejects_invalid_targets(report, tmp_path, invalid):
    testcase = report.testcases[0]
    if invalid == "successful":
        testcase.result = Result.SUCCESS
    else:
        testcase.modules = testcase.get_modules(Result.SUCCESS)

    with pytest.raises(ValueError, match="failed test case"):
        evaluation.build_initial_state(
            tmp_path / "report.json",
            report,
            testcase,
            lookup_path=tmp_path,
        )


@pytest.fixture
def prediction(mocker, report, tmp_path):
    """Prepare real schemas with mocked graph execution and resources.

    Args:
        mocker (Any): Pytest mock fixture.
        report (ReportModel): Verified local report.
        tmp_path (Path): Temporary report directory.

    Returns:
        SimpleNamespace: Prediction inputs and mocked dependencies.
    """
    find = mocker.patch.object(
        runner,
        "load_report",
        return_value=(tmp_path / "report.json", report),
    )
    settings = {
        "app_name": "App",
        "organization": "org",
        "project": "project",
        "area_path": "project\\app",
        "target_version": "1.0",
        "target_organization": "org",
        "target_project": "project",
        "repo_path": "repo",
        "branch": "main",
    }
    load_context = mocker.patch(
        "config.ApplicationConfig.from_yaml",
        side_effect=AssertionError("Prediction must not read YAML"),
    )
    constructors = {}
    for name in (
        "ReportInspectorAgent",
        "ImageInspectorAgent",
        "AzureDevOpsInspectorAgent",
        "CodeInspectorAgent",
    ):
        inspector_class = getattr(runner, name)
        inspector = MagicMock(spec=inspector_class)
        inspector.get_capability.side_effect = partial(
            inspector_class.get_capability, inspector
        )
        constructors[name] = mocker.patch.object(
            runner, name, return_value=inspector
        )
        if name == "ReportInspectorAgent":
            constructors[
                name
            ].make_context.side_effect = inspector_class.make_context
    mcp = mocker.patch.object(runner, "AzureDevOpsMCP")
    adapter = mcp.return_value
    adapter.__aenter__ = AsyncMock(return_value=adapter)
    adapter.__aexit__ = AsyncMock(return_value=False)
    mocker.patch.object(
        runner,
        "get_base_model",
        return_value=GenericFakeChatModel(messages=iter([])),
    )
    builder = mocker.patch.object(runner, "build_graph")
    initial = evaluation.build_initial_state(
        tmp_path / "report.json",
        report,
        report.testcases[0],
        lookup_path=tmp_path,
    )
    evidence = next(iter(initial.evidences.values()))
    fact = FactItem(
        id="F1", statement="The test failed.", evidence_ids=[evidence.id]
    )
    response = RootCauseItem(
        type="TEST_SCRIPT_BUG",
        description="The test has an incorrect expectation.",
        confidence=0.8,
        reason="The expectation conflicts with the required behavior.",
        facts=[fact],
        reasons=[
            ReasonItem(
                explanation="The expectation is incorrect.",
                fact_ids=["F1"],
                stance="supports",
            )
        ],
        limitations=[],
        evidence_list=[evidence],
    )
    builder.return_value.ainvoke = AsyncMock(
        return_value={
            "input": initial.input,
            "result": response,
            "stop_reason": "conclusion_supported",
        }
    )
    tags = {
        "testcase_name": "Case",
        "expected_root_cause_type": "EXPECTED_LABEL",
        "difficulty": "EXPECTED_DIFFICULTY",
    }
    trace = mocker.patch.object(evaluation.mlflow, "update_current_trace")
    timing = mocker.patch.object(
        evaluation.measuring_util, "record_timing", return_value=0
    )
    return SimpleNamespace(
        kwargs={
            "target_testcase": {
                "run_id": "case-run",
                "name": "stale dataset name",
                "untrusted_extra": "EXPECTED_LABEL",
            },
            "dataset_record_id": "record-1",
            "report_name": "Report",
            "report_id": "report-id",
            "application": make_application(
                context_key="app",
                repository={
                    "target_organization": "org",
                    "target_project": "project",
                    "repo_path": "repo",
                    "branch": "main",
                },
            ),
            "lookup_path": tmp_path,
            "trace_tags_by_record_id": {"record-1": tags},
            "evidence_turn_budget": 0,
            "max_retries": 0,
            "max_model_calls": 2,
            "inspector_max_model_calls": 4,
            "recursion_limit": 51,
        },
        tags=deepcopy(tags),
        report=report,
        find=find,
        settings=settings,
        load_context=load_context,
        constructors=constructors,
        mcp=mcp,
        adapter=adapter,
        builder=builder,
        response=response,
        trace=trace,
        timing=timing,
    )


@pytest.mark.anyio
@pytest.mark.parametrize("include_code_inspector", [False, True])
@pytest.mark.parametrize("code_configured", [False, True])
async def test_prediction_wires_graph_without_expected_answers(
    prediction, include_code_inspector, code_configured
):
    if not code_configured:
        prediction.kwargs["application"] = prediction.kwargs[
            "application"
        ].model_copy(update={"repository": None})
        for field in CodeInspectorContext.model_fields:
            prediction.settings.pop(field, None)
        if include_code_inspector:
            with pytest.raises(
                ValueError, match="code context fields are missing"
            ):
                await evaluation.run_prediction.__wrapped__(
                    **prediction.kwargs,
                    include_code_inspector=True,
                )
            prediction.mcp.assert_not_called()
            return
    result = await evaluation.run_prediction.__wrapped__(
        **prediction.kwargs,
        include_code_inspector=include_code_inspector,
    )
    assert result == {
        "root_cause": prediction.response.model_dump(mode="json")
    }
    assert evaluation.RootCauseContract()(outputs=result).value is True
    prediction.load_context.assert_not_called()
    graph_config = prediction.builder.call_args.args[0]
    assert graph_config.application is prediction.kwargs["application"]
    assert graph_config.retries_for("extract_facts") == 0
    assert graph_config.max_model_calls == 2
    invoke = prediction.builder.return_value.ainvoke
    state = invoke.call_args.args[0]
    context = invoke.call_args.kwargs["context"]
    assert state.input.testcase_name == "Case"
    assert context.evidence_turn_budget == 0
    assert invoke.call_args.kwargs["config"] == {
        "recursion_limit": 51,
        "metadata": {"dataset_record_id": "record-1"},
    }
    agent_inputs = repr(state) + repr(context)
    assert "EXPECTED_LABEL" not in agent_inputs
    assert "EXPECTED_DIFFICULTY" not in agent_inputs
    assert prediction.kwargs["trace_tags_by_record_id"]["record-1"] == (
        prediction.tags
    )
    assert prediction.trace.call_args.kwargs["tags"]["module"] == "graph"
    assert (
        prediction.trace.call_args.kwargs["tags"]["inspector_max_model_calls"]
        == "4"
    )
    assert (
        prediction.builder.call_args.args[1].find_evidence._inspectors.get(
            "code"
        )
        is not None
    ) == (include_code_inspector)
    prediction.find.assert_called_once_with(
        prediction.kwargs["lookup_path"],
        report_name="Report",
        report_id="report-id",
    )
    prediction.adapter.__aexit__.assert_awaited_once()


@pytest.mark.anyio
async def test_prediction_supplies_selected_testcase_image_references(
    prediction,
):
    module = prediction.report.testcases[0].modules[0]
    module.logs.append(
        LogModel.from_dict(
            {
                "index": 13,
                "level": "FAILURE",
                "image": "images/failure.jpg",
            }
        )
    )

    await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    context = prediction.builder.return_value.ainvoke.call_args.kwargs[
        "context"
    ]
    assert len(context.inspection.image_inspector.image_references) == 1
    reference = context.inspection.image_inspector.image_references[0]
    assert reference.file_path == "images/failure.jpg"
    assert reference.module_run_id == module.run_id
    assert reference.log_index == 13


@pytest.mark.anyio
@pytest.mark.parametrize("stage", ["mcp", "build", "invoke", "cancel"])
async def test_prediction_closes_resources_after_failure(prediction, stage):
    error = (
        asyncio.CancelledError()
        if stage == "cancel"
        else RuntimeError("prediction failed")
    )
    targets = {
        "context": prediction.load_context,
        "mcp": prediction.adapter.__aenter__,
        "build": prediction.builder,
        "invoke": prediction.builder.return_value.ainvoke,
        "cancel": prediction.builder.return_value.ainvoke,
    }
    targets[stage].side_effect = error

    with pytest.raises(type(error)):
        await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    if stage in {"build", "invoke", "cancel"}:
        prediction.adapter.__aexit__.assert_awaited_once()
    else:
        prediction.adapter.__aexit__.assert_not_awaited()


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", ["absent", "successful", "no_modules"])
async def test_prediction_rejects_invalid_targets_before_index(
    prediction, invalid
):
    if invalid == "absent":
        prediction.report.testcases = []
    elif invalid == "successful":
        prediction.report.testcases[0].result = Result.SUCCESS
    else:
        prediction.report.testcases[0].modules = []

    with pytest.raises(ValueError):
        await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    prediction.mcp.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", [None, {"type": "INVALID"}])
async def test_prediction_rejects_missing_or_invalid_result(
    prediction, invalid
):
    output = prediction.builder.return_value.ainvoke.return_value
    output["result"] = invalid

    with pytest.raises((RuntimeError, ValueError)):
        await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    prediction.adapter.__aexit__.assert_awaited_once()


@pytest.mark.anyio
async def test_prediction_records_existing_setup_timing_names(prediction):
    await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    assert [call.args[0] for call in prediction.timing.call_args_list] == [
        "setup.report_load",
        "setup.target_validation",
        "setup.context_load",
        "setup.mcp_startup",
        "setup.graph_build",
        "setup.total",
    ]


@pytest.mark.anyio
async def test_prediction_attributes_selection_failure_to_record(prediction):
    prediction.report.testcases = []

    with pytest.raises(ValueError) as error:
        await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    assert error.value.__notes__ == ["Dataset record ID: record-1"]
    assert [call.args[0] for call in prediction.timing.call_args_list] == [
        "setup.report_load",
    ]
    prediction.mcp.assert_not_called()


@pytest.mark.anyio
async def test_prediction_preserves_missing_diagnosis_message(prediction):
    prediction.builder.return_value.ainvoke.return_value["result"] = None

    with pytest.raises(
        RuntimeError, match="Graph returned no diagnosis for record record-1"
    ) as error:
        await evaluation.run_prediction.__wrapped__(**prediction.kwargs)

    assert isinstance(error.value.__cause__, runner.MissingDiagnosisError)
    prediction.adapter.__aexit__.assert_awaited_once()


@pytest.fixture(autouse=True)
def databricks_available(mocker):
    """Skip the real Databricks setup check in mocked evaluation tests.

    Args:
        mocker (Any): Pytest mock fixture.
    Returns:
        MagicMock: Patched setup check.
    """
    return mocker.patch.object(evaluation, "require_databricks")


@pytest.mark.parametrize(
    "option,value",
    [
        ("--max-concurrency", "0"),
        ("--evidence-turn-budget", "-1"),
        ("--max-retries", "-1"),
        ("--max-model-calls", "0"),
        ("--inspector-max-model-calls", "0"),
        ("--inspector-max-model-calls", "-1"),
        ("--inspector-max-model-calls", "invalid"),
        ("--recursion-limit", "0"),
        ("--code-inspector", "maybe"),
        # Abbreviations are rejected.
        ("--max-retr", "1"),
        # Retired spellings are rejected.
        ("--context_key", "app"),
        ("--inspection-budget", "1"),
        ("--workers", "2"),
        ("--config", "index.yaml"),
        ("--dataset-name", "catalog.schema.table"),
        ("--experiment-path", "/Shared/x"),
    ],
)
def test_cli_rejects_invalid_options_before_services(mocker, option, value):
    config = patch_dataset(mocker, evaluation)
    repository = mocker.patch.object(evaluation, "MLflowDatasetRepository")

    with pytest.raises(SystemExit):
        evaluation.main(["--context-key", "app", option, value])

    config.assert_not_called()
    repository.assert_not_called()


@pytest.mark.parametrize(
    "record_arguments,expected",
    [
        ([], None),
        (["--record-id", "rec-1,rec-2"], ["rec-1", "rec-2"]),
        (["--record-id", "rec-1", "--record-id", "rec-2"], ["rec-1", "rec-2"]),
        (["--record-id", " rec-1 , ,rec-2 "], ["rec-1", "rec-2"]),
        (["--record-id", "rec-1,rec-2", "--record-id", "rec-3"], ["rec-1", "rec-2", "rec-3"]),
        (["--record-id="], None),
        (["--record-id", ""], None),
    ],
)
def test_record_ids_accept_commas_and_repeats(
    mocker, tmp_path, record_arguments, expected
):
    application = make_application(context_key="app").model_copy(
        update={"lookup_path": tmp_path}
    )
    mocker.patch.object(
        evaluation.ApplicationConfig, "from_yaml", return_value=application
    )
    patch_dataset(
        mocker,
        evaluation,
        return_value=SimpleNamespace(
            dataset_name="dataset", experiment_path="/Shared/x", reports_path=None
        ),
    )
    mocker.patch.object(evaluation.mlflow, "active_run", return_value=None)
    mocker.patch.object(evaluation.mlflow, "set_tracking_uri")
    mocker.patch.object(evaluation.mlflow, "set_experiment")
    mocker.patch.object(evaluation, "configure_tracing")
    mocker.patch.object(evaluation, "MLflowDatasetRepository")
    prepare = mocker.patch.object(
        evaluation.data_util,
        "prepare_evaluation_data",
        side_effect=RuntimeError("stop after selection"),
    )

    with pytest.raises(RuntimeError, match="stop after selection"):
        evaluation.main(["--context-key", "app", *record_arguments])

    assert prepare.call_args.args[1] == expected


@pytest.mark.parametrize("enabled", [False, True])
def test_code_inspector_is_off_unless_requested(mocker, tmp_path, enabled):
    application = make_application(context_key="app").model_copy(
        update={"lookup_path": tmp_path}
    )
    mocker.patch.object(
        evaluation.ApplicationConfig, "from_yaml", return_value=application
    )
    patch_dataset(
        mocker,
        evaluation,
        return_value=SimpleNamespace(
            dataset_name="", experiment_path="/Shared/x", reports_path=None
        ),
    )
    mocker.patch.dict(
        evaluation.os.environ, {"DATABRICKS_DATASET_TABLE_NAME": ""}
    )
    argv = ["--context-key", "app"] + (["--code-inspector"] if enabled else [])

    if enabled:
        # The context has no repository, so enabling the inspector must fail.
        with pytest.raises(ValueError, match="Code inspection is enabled"):
            evaluation.main(argv)
    else:
        # Disabled by default: validation reaches the dataset check instead.
        with pytest.raises(SystemExit):
            evaluation.main(argv)


@pytest.mark.parametrize("empty_optional", [False, True])
@pytest.mark.parametrize("checkpointed", [False, True])
@pytest.mark.parametrize("override", [False, True])
@pytest.mark.parametrize("lookup_source", ["absolute", "relative", "fallback"])
def test_main_selects_records_and_forwards_graph_options(
    mocker, tmp_path, report, checkpointed, override, lookup_source,
    empty_optional, databricks_available,
):
    configured_reports = tmp_path / "configured" if override else tmp_path
    configured_reports.mkdir(exist_ok=True)
    if lookup_source == "relative":
        mocker.patch.object(evaluation, "PROJECT_ROOT", tmp_path.parent)
        lookup_config = {
            "lookup_path": str(configured_reports.relative_to(tmp_path.parent))
        }
    elif lookup_source == "fallback":
        lookup_config = {}
        mocker.patch.dict(
            evaluation.os.environ,
            {"LOOKUP_TEST_PATH": str(configured_reports)},
        )
    else:
        lookup_config = {"lookup_path": str(configured_reports)}
    patch_application(mocker, evaluation, return_value={"app": lookup_config})
    mocker.patch.dict(evaluation.os.environ, {})
    records = [
        {
            "dataset_record_id": f"record-{index}",
            "inputs": {"target_testcase": report.testcases[0].to_dict()},
            "expectations": {
                "root_cause_type": "TEST_SCRIPT_BUG",
                "root_cause_description": "Incorrect expectation.",
            },
            "tags": {
                "status": status,
                "root_cause_type": "TEST_SCRIPT_BUG",
                "difficulty": "MEDIUM",
                "report_name": "Report",
                "report_run_id": "report-id",
            },
        }
        for index, status in enumerate(["audited", "pending", "rejected"])
    ]
    mocker.patch.object(evaluation.mlflow, "active_run", return_value=None)
    mocker.patch.object(evaluation.mlflow, "set_tracking_uri")
    experiment = mocker.patch.object(evaluation.mlflow, "set_experiment")
    mocker.patch.object(evaluation, "configure_tracing")
    patch_dataset(
        mocker,
        evaluation,
        return_value=SimpleNamespace(
            dataset_name="configured-dataset",
            experiment_path="/Shared/configured",
            reports_path=tmp_path,
        ),
    )
    repository = mocker.patch.object(evaluation, "MLflowDatasetRepository")
    dataset = repository.return_value.get_dataset.return_value
    dataset.dataset_id = "dataset-id"
    dataset.name = "dataset-name"
    dataset.to_df.return_value = pd.DataFrame(records)
    mocker.patch.object(
        evaluation, "get_base_model", return_value="azure:/judge"
    )
    start_run = mocker.patch.object(evaluation.mlflow, "start_run")
    log_params = mocker.patch.object(evaluation.mlflow, "log_params")
    evaluate = mocker.patch.object(
        evaluation.mlflow.genai,
        "evaluate",
        return_value=SimpleNamespace(
            result_df=pd.DataFrame([{}, {}]), run_id="run-id"
        ),
    )
    checkpoint = mocker.patch.object(
        evaluation.checkpoint_util, "evaluate_checkpointed"
    )
    argv = [
        "--context-key",
        "app",
        "--max-concurrency",
        "2",
        "--allow-pending",
        "--evidence-turn-budget",
        "0",
        "--max-retries",
        "0",
        "--max-model-calls",
        "4",
        "--recursion-limit",
        "81",
        "--inspector-max-model-calls",
        "5",
        "--timeout",
        "321",
    ]
    if override:
        # Explicitly disabling matches the default.
        argv.append("--no-code-inspector")
    if checkpointed:
        argv.extend(["--checkpoint-dir", str(tmp_path / "checkpoints")])
    if override:
        argv.extend(
            [
                "--dataset",
                "override-dataset",
                "--experiment",
                "/Shared/override",
                "--lookup-path",
                str(tmp_path),
            ]
        )

    if empty_optional:
        for option in (
            "--index",
            "--checkpoint-dir",
            "--dataset",
            "--lookup-path",
            "--experiment",
            "--run-name",
        ):
            if option not in argv:
                argv.extend([option, ""])

    evaluation.main(argv)

    databricks_available.assert_called_once_with("Graph evaluation")
    repository.return_value.get_dataset.assert_called_once_with(
        dataset_name="override-dataset" if override else "configured-dataset"
    )
    experiment.assert_called_once_with(
        "/Shared/override" if override else "/Shared/configured"
    )
    options = {
        "include_code_inspector": False,
        "evidence_turn_budget": 0,
        "max_retries": 0,
        "max_model_calls": 4,
        "inspector_max_model_calls": 5,
        "recursion_limit": 81,
    }
    if checkpointed:
        evaluate.assert_not_called()
        start_run.assert_not_called()
        data, predict, scorers, directory, workers, scope = (
            checkpoint.call_args.args
        )
        assert directory == tmp_path / "checkpoints"
        assert workers == 2
        assert scope["application"] == predict.keywords[
            "application"
        ].model_dump(mode="json")
        assert (
            scope["investigation"]["retry_overrides"]["extract_facts"] is None
        )
        assert scope["investigation"]["max_retries"] == 0
        evaluation.ApplicationConfig.from_yaml.assert_called_once()
        assert scope["evaluator"] == "graph"
        assert scope["dataset_id"] == "dataset-id"
        assert scope["timeout"] == 321
        assert all(scope[key] == value for key, value in options.items())
    else:
        checkpoint.assert_not_called()
        call = evaluate.call_args.kwargs
        data = call["data"]
        predict = call["predict_fn"]
        scorers = call["scorers"]
        log_params.assert_called_once_with(
            {
                **options,
                "budget_unit": "evidence_turn",
                "inspector_budget_scope": "inspector_per_evidence_turn",
            }
        )
        assert start_run.call_args.kwargs["tags"]["module"] == "graph"
        assert start_run.call_args.kwargs["run_name"].startswith(
            "graph_evaluation_"
        )
    assert len(data) == 2
    assert all("expectations" not in row["inputs"] for row in data)
    assert predict.func is evaluation.run_prediction
    assert all(
        predict.keywords[key] == value for key, value in options.items()
    )
    assert predict.keywords["application"].context_key == "app"
    assert predict.keywords["lookup_path"] == tmp_path
    assert set(predict.keywords["trace_tags_by_record_id"]) == {
        "record-0",
        "record-1",
    }
    assert [scorer.name for scorer in scorers] == [
        "root_cause_contract",
        "type_correctness",
        "detail_correctness",
    ]
    assert evaluation.os.environ["MLFLOW_GENAI_EVAL_ASYNC_TIMEOUT"] == "321"
    assert evaluation.os.environ["MLFLOW_GENAI_EVAL_MAX_WORKERS"] == (
        "1" if checkpointed else "2"
    )
