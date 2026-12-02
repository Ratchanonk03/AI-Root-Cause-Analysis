"""Verify investigation execution without model calls or external services."""

import asyncio
import json
from copy import deepcopy
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain_core.language_models.fake_chat_models import (
    GenericFakeChatModel,
)

from config import (
    ApplicationConfig,
    InvestigationConfig,
    RepositoryConfig,
    WorkItemConfig,
)
from data_models.root_cause.root_cause_item import RootCauseItem
from graphs import runner
from llms.agents.code_inspector.schemas import CodeInspectorContext
from parser.models.enums import Result


def _application(execution, key):
    if key is None:
        return None
    if execution is None:
        from azure_dev_ops_helpers import make_application

        return make_application(context_key=key)
    values = execution.settings
    return ApplicationConfig(
        context_key=key,
        app_name="Application",
        work_items=values.azure_dev_ops_inspector,
        repository=(
            RepositoryConfig.model_validate(values.code_inspector.model_dump())
            if values.code_inspector is not None
            else None
        ),
    )


REPORT_XML = """<?xml version="1.0" encoding="utf-8"?>
<report>
  <activity rid="report-run" type="test-suite" result="Failed">
    <activity rid="case-run" type="test-case" result="Failed"
              testcontainerid="case-id" displayName="My Test">
      <activity rid="module-run" type="test-module" result="Failed"
                moduleid="module-id" displayName="Failed Module" />
      <activity rid="passed-run" type="test-module" result="Success"
                moduleid="passed-id" displayName="Passed Module" />
    </activity>
  </activity>
</report>
"""


@pytest.fixture
def report_xml(tmp_path: Path) -> Path:
    """Write a minimal Ranorex XML report.

    Args:
        tmp_path (Path): Temporary test directory.
    Returns:
        Path: Report containing one failed test case.
    """
    path = tmp_path / "report.rxlog.data"
    path.write_text(REPORT_XML, encoding="utf-8")
    return path


@pytest.fixture
def execution(report_xml, mocker):
    """Keep real parsing and schemas while mocking external execution.

    Args:
        report_xml (Path): XML report to parse.
        mocker (Any): Pytest mock fixture.
    Returns:
        SimpleNamespace: Mocked services and a completed diagnosis.
    """
    settings = SimpleNamespace(
        azure_dev_ops_inspector=WorkItemConfig(
            organization="org",
            project="project",
            area_path="project\\app",
            target_version="1.0",
        ),
        code_inspector=CodeInspectorContext(
            target_organization="org",
            target_project="project",
            repo_path="repo",
            branch="main",
        ),
    )
    load_context = mocker.patch(
        "config.ApplicationConfig.from_yaml",
        side_effect=AssertionError(
            "Runner must consume preloaded configuration"
        ),
    )
    constructors = {}
    inspector_classes = {}
    for name in (
        "ReportInspectorAgent",
        "ImageInspectorAgent",
        "AzureDevOpsInspectorAgent",
        "CodeInspectorAgent",
    ):
        inspector_class = getattr(runner, name)
        inspector_classes[name] = inspector_class
        inspector = MagicMock(spec=inspector_class)
        inspector.get_capability.side_effect = partial(
            inspector_class.get_capability, inspector
        )
        if name == "ReportInspectorAgent":
            inspector.make_context.side_effect = inspector_class.make_context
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
    diagnosis = RootCauseItem(
        description="Insufficient evidence for a specific cause.",
        facts=[],
        reasons=[],
        limitations=[],
    )

    async def complete(state, **kwargs):
        """Return graph output retaining the actual initial evidence.

        Args:
            state (GraphState): Initial graph state.
            **kwargs (Any): Graph execution settings.
        Returns:
            dict: Completed graph output.
        """
        return {
            "input": state.input,
            "resource": state.resource,
            "evidences": state.evidences,
            "pending_evidence_ids": state.pending_evidence_ids,
            "stop_reason": "exhausted",
            "result": diagnosis,
        }

    builder = mocker.patch.object(runner, "build_graph")
    builder.return_value.ainvoke = AsyncMock(side_effect=complete)
    return SimpleNamespace(
        path=report_xml,
        settings=settings,
        load_context=load_context,
        constructors=constructors,
        inspector_classes=inspector_classes,
        mcp=mcp,
        adapter=adapter,
        builder=builder,
        diagnosis=diagnosis,
    )


@pytest.mark.anyio
async def test_execution_registers_evidence_with_default_inspectors(
    execution,
):
    final = await runner.execute_investigation(
        execution.path,
        runner.TestCaseSelector(name="My Test"),
        settings=InvestigationConfig(),
    )

    invoke = execution.builder.return_value.ainvoke
    state = invoke.call_args.args[0]
    context = invoke.call_args.kwargs["context"]
    config = execution.builder.call_args.args[0]
    items = list(state.evidences.values())
    assert [item.alias for item in items] == ["E1"]
    assert state.pending_evidence_ids == [item.id for item in items]
    assert "modules" not in json.loads(items[0].content)["testcase"]
    assert (
        json.loads(items[0].content)["testcase"]["module_summary"][0]["run_id"]
        == "module-run"
    )
    assert all(item.source.testcase_run_id == "case-run" for item in items)
    assert "vector_db" not in type(state.resource).model_fields
    assert state.resource.report_path == str(execution.path.resolve())
    assert context.inspection.image_inspector.lookup_path == str(
        execution.path.parent
    )
    assert [item.inspector for item in context.inspector_capabilities] == [
        "report",
        "image",
    ]
    assert context.evidence_turn_budget == 3
    assert config.retries_for("extract_facts") == 3
    assert config.max_model_calls == 2
    assert (
        execution.builder.call_args.args[1].find_evidence._inspectors.get(
            "azure_dev_ops"
        )
        is None
    )
    for name in ("ReportInspectorAgent", "ImageInspectorAgent"):
        execution.constructors[name].assert_called_once_with(max_model_calls=6)
    assert invoke.call_args.kwargs["config"] == {"recursion_limit": 100}
    assert final.result == execution.diagnosis
    assert "vector_db" not in type(final.resource).model_fields
    execution.load_context.assert_not_called()
    execution.mcp.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("code_configured", [False, True])
@pytest.mark.parametrize("mode", ["automatic", "enabled", "disabled"])
async def test_execute_investigation_enables_configured_inspectors(
    execution, code_configured, mode
):
    if not code_configured:
        execution.settings.code_inspector = None

    if mode == "enabled" and not code_configured:
        with pytest.raises(
            ValueError, match="code context fields are missing"
        ):
            InvestigationConfig(
                application=_application(execution, "app"),
                code_inspection=mode,
            )
        execution.mcp.assert_not_called()
        execution.builder.assert_not_called()
        return

    settings = InvestigationConfig(
        application=_application(execution, "app"),
        code_inspection=mode,
    )
    await runner.execute_investigation(
        execution.path,
        runner.TestCaseSelector(name="My Test"),
        settings=settings,
    )

    context = execution.builder.return_value.ainvoke.call_args.kwargs[
        "context"
    ]
    assert context.inspection.azure_dev_ops_inspector.resource.scope == (
        execution.settings.azure_dev_ops_inspector
    )
    code_enabled = code_configured and mode != "disabled"
    assert context.inspection.code_inspector == (
        execution.settings.code_inspector if code_enabled else None
    )
    execution.load_context.assert_not_called()
    assert execution.mcp.call_args.kwargs["organization"] == "org"
    assert "tool_wrappers" not in execution.mcp.call_args.kwargs
    assert [item.inspector for item in context.inspector_capabilities] == (
        ["report", "image"]
        + (["code"] if code_enabled else [])
        + ["azure_dev_ops"]
    )
    code = execution.constructors["CodeInspectorAgent"]
    if code_enabled:
        code.assert_called_once_with(
            azure_dev_ops_mcp=execution.adapter,
            max_model_calls=6,
        )
    else:
        code.assert_not_called()
    execution.adapter.__aexit__.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize("evidence_turn_budget,max_retries", [(5, 4), (0, 0)])
async def test_execute_investigation_applies_custom_budgets(
    execution, evidence_turn_budget, max_retries
):
    """Apply custom budgets to the context, nodes, and enabled inspectors.

    Args:
        execution (SimpleNamespace): Mocked runner dependencies.
        evidence_turn_budget (int): Allowed evidence turns.
        max_retries (int): Allowed correction retries.
    """
    await runner.execute_investigation(
        execution.path,
        runner.TestCaseSelector(name="My Test"),
        settings=InvestigationConfig(
            application=_application(execution, "app"),
            evidence_turn_budget=evidence_turn_budget,
            max_model_calls=4,
            inspector_max_model_calls=8,
            max_retries=max_retries,
            recursion_limit=150,
        ),
    )

    invoke = execution.builder.return_value.ainvoke
    context = invoke.call_args.kwargs["context"]
    config = execution.builder.call_args.args[0]
    assert context.evidence_turn_budget == evidence_turn_budget
    assert config.max_model_calls == 4
    for name in (
        "extract_facts",
        "update_hypotheses",
        "identify_gap",
        "finalize_root_cause",
    ):
        assert config.retries_for(name) == max_retries
    assert invoke.call_args.kwargs["config"] == {"recursion_limit": 150}
    for name, constructor in execution.constructors.items():
        expected = {"max_model_calls": 8}
        if name == "CodeInspectorAgent":
            expected["azure_dev_ops_mcp"] = execution.adapter
        constructor.assert_called_once_with(**expected)


@pytest.mark.anyio
@pytest.mark.parametrize(
    "name,minimum",
    [
        ("evidence_turn_budget", 0),
        ("max_model_calls", 1),
        ("inspector_max_model_calls", 1),
        ("max_retries", 0),
        ("recursion_limit", 1),
    ],
)
@pytest.mark.parametrize("invalid", ["below_minimum", True, 1.5, "2", None])
async def test_execute_investigation_rejects_invalid_budgets_before_setup(
    execution, name, minimum, invalid
):
    """Reject invalid types and ranges before report or service setup.

    Args:
        execution (SimpleNamespace): Mocked runner dependencies.
        name (str): Budget argument to validate.
        minimum (int): Lowest permitted value.
        invalid (Any): Invalid value or below-minimum selector.
    """
    value = minimum - 1 if invalid == "below_minimum" else invalid
    with pytest.raises(ValueError, match=name):
        await runner.execute_investigation(
            execution.path.with_name("missing.xml"),
            runner.TestCaseSelector(name="My Test"),
            settings=InvestigationConfig(
                **{name: value},
            ),
        )

    execution.load_context.assert_not_called()
    execution.mcp.assert_not_called()
    for constructor in execution.constructors.values():
        constructor.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stage", ["mcp", "build", "invoke", "cancel", "no_result"]
)
async def test_execute_investigation_releases_resources_after_failure(
    execution, stage
):
    error = (
        asyncio.CancelledError()
        if stage == "cancel"
        else RuntimeError("execution failed")
    )
    invoke = execution.builder.return_value.ainvoke
    if stage == "context":
        execution.load_context.side_effect = error
    elif stage == "mcp":
        execution.adapter.__aenter__.side_effect = error
    elif stage == "build":
        execution.builder.side_effect = error
    elif stage == "no_result":
        invoke.side_effect = None
        invoke.return_value = {
            "input": {"report_name": "report", "testcase_name": "My Test"}
        }
    else:
        invoke.side_effect = error

    with pytest.raises(type(error)):
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name="My Test"),
            settings=InvestigationConfig(
                application=_application(execution, "app"),
            ),
        )

    if stage in ("context", "mcp"):
        execution.adapter.__aexit__.assert_not_awaited()
    else:
        execution.adapter.__aexit__.assert_awaited_once()


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", ["missing_file", "blank_context"])
async def test_execute_investigation_rejects_invalid_inputs_before_indexing(
    execution, invalid
):
    path = execution.path
    context_key = None
    if invalid == "missing_file":
        path = path.with_name("missing.xml")
        expected_error = FileNotFoundError
    else:
        context_key = " "
        expected_error = ValueError

    with pytest.raises(expected_error):
        await runner.execute_investigation(
            path,
            runner.TestCaseSelector(name="My Test"),
            settings=InvestigationConfig(
                application=_application(execution, context_key),
            ),
        )


@pytest.mark.parametrize(
    "values",
    [
        {},
        {"name": "Case", "run_id": "run"},
        {"name": ""},
        {"name": " "},
        {"run_id": ""},
        {"run_id": " "},
        {"name": 1},
        {"run_id": False},
        {"name": "Case", "extra": "value"},
    ],
)
def test_selector_rejects_invalid_inputs(values):
    with pytest.raises(ValueError):
        runner.TestCaseSelector(**values)


@pytest.mark.parametrize(
    "values",
    [
        {"code_inspection": "enabled"},
        {"code_inspection": "unknown"},
        {"context_key": " "},
        {"context_key": 1},
        {"extra": "value"},
    ],
)
def test_settings_reject_invalid_configuration(values):
    with pytest.raises(ValueError):
        InvestigationConfig(**values)


def test_settings_and_selector_are_immutable():
    settings = InvestigationConfig()
    selector = runner.TestCaseSelector(name="My Test")

    with pytest.raises(ValueError, match="frozen"):
        settings.max_retries = 0
    with pytest.raises(ValueError, match="frozen"):
        selector.name = "Another case"


@pytest.mark.anyio
@pytest.mark.parametrize("name", ["my test", "Missing"])
async def test_name_selection_is_exact_and_precedes_setup(execution, name):
    with pytest.raises(ValueError, match="not found"):
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name=name),
            settings=InvestigationConfig(),
        )

    execution.builder.assert_not_called()
    execution.mcp.assert_not_called()
    for constructor in execution.constructors.values():
        constructor.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize(
    "invalid", ["duplicate", "successful", "no_failed_modules"]
)
async def test_invalid_target_is_rejected_before_setup(
    execution, mocker, invalid
):
    path, report = runner.load_report(execution.path)
    testcase = report.testcases[0]
    if invalid == "duplicate":
        report.testcases.append(deepcopy(testcase))
        message = "Multiple test cases"
    else:
        if invalid == "successful":
            testcase.result = Result.SUCCESS
        else:
            testcase.modules = testcase.get_modules(Result.SUCCESS)
        message = "failed test case"
    mocker.patch.object(runner, "load_report", return_value=(path, report))

    with pytest.raises(ValueError, match=message):
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name="My Test"),
            settings=InvestigationConfig(),
        )

    execution.builder.assert_not_called()
    execution.mcp.assert_not_called()


@pytest.mark.anyio
async def test_run_id_selection_uses_loaded_report(execution):
    result = await runner.execute_investigation(
        execution.path,
        runner.TestCaseSelector(run_id="case-run"),
        settings=InvestigationConfig(),
    )

    assert result.input.testcase_name == "My Test"
    assert result.input.testcase_run_id == "case-run"


@pytest.mark.anyio
async def test_missing_run_id_fails_before_resource_setup(execution):
    with pytest.raises(ValueError, match="run ID not found"):
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(run_id="absent"),
            settings=InvestigationConfig(),
        )

    execution.builder.assert_not_called()
    execution.mcp.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("context_key", [None, "app"])
async def test_milestones_report_completed_setup_in_order(
    execution, context_key
):
    milestones = []
    await runner.execute_investigation(
        execution.path,
        runner.TestCaseSelector(name="My Test"),
        settings=InvestigationConfig(
            application=_application(execution, context_key)
        ),
        on_milestone=milestones.append,
    )

    assert milestones == (
        ["report_ready", "testcase_ready", "context_ready"]
        + (["mcp_ready"] if context_key else [])
        + ["graph_ready"]
    )


@pytest.mark.anyio
@pytest.mark.parametrize(
    "stage",
    [
        "report_ready",
        "testcase_ready",
        "context_ready",
        "mcp_ready",
        "graph_ready",
    ],
)
async def test_callback_failure_propagates_and_closes_open_resources(
    execution, stage
):
    failure = RuntimeError("observer failed")

    def observe(milestone):
        """Fail when the selected milestone completes.

        Args:
            milestone (str): Completed setup milestone.
        Raises:
            RuntimeError: The selected milestone is reached.
        """
        if milestone == stage:
            raise failure

    with pytest.raises(RuntimeError, match="observer failed") as error:
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name="My Test"),
            settings=InvestigationConfig(
                application=_application(execution, "app")
            ),
            on_milestone=observe,
        )

    assert error.value is failure
    execution.builder.return_value.ainvoke.assert_not_awaited()
    if stage in {"mcp_ready", "graph_ready"}:
        execution.adapter.__aexit__.assert_awaited_once()
    else:
        execution.adapter.__aexit__.assert_not_awaited()


@pytest.mark.anyio
async def test_metadata_is_copied_and_reasoning_model_is_shared(execution):
    metadata = {"dataset_record_id": "record-1"}
    await runner.execute_investigation(
        execution.path,
        runner.TestCaseSelector(name="My Test"),
        settings=InvestigationConfig(),
        metadata=metadata,
    )

    dependencies = execution.builder.call_args.args[1]
    assert all(
        model is dependencies.find_evidence.model
        for model in (
            dependencies.extract_facts,
            dependencies.update_hypotheses,
            dependencies.identify_gap,
            dependencies.finalize_root_cause,
        )
    )
    actual = execution.builder.return_value.ainvoke.call_args.kwargs["config"][
        "metadata"
    ]
    assert actual == metadata
    assert actual is not metadata
    actual["extra"] = "changed"
    assert metadata == {"dataset_record_id": "record-1"}


@pytest.mark.anyio
async def test_directory_investigation_loads_once_and_uses_report_folder(
    execution, mocker
):
    _, report = runner.load_report(execution.path)
    original = deepcopy(report.to_dict())
    path = execution.path.parent / "parsed" / "run" / "report.json"
    path.parent.mkdir(parents=True)
    path.write_text(report.to_json(), encoding="utf-8")
    parse = mocker.spy(type(report), "from_json")

    result = await runner.execute_investigation(
        execution.path.parent,
        runner.TestCaseSelector(run_id="case-run"),
        settings=InvestigationConfig(),
        report_name="report",
        report_id="report-run",
    )

    parse.assert_called_once_with(path)
    state = execution.builder.return_value.ainvoke.call_args.args[0]
    context = execution.builder.return_value.ainvoke.call_args.kwargs[
        "context"
    ]
    assert state.resource.report_path == str(path)
    assert state.resource.lookup_path == str(path.parent)
    assert context.inspection.image_inspector.lookup_path == str(path.parent)
    assert (
        context.inspection.report_inspector.resource.report.to_dict()
        == original
    )
    assert result.input.testcase_run_id == "case-run"


@pytest.mark.anyio
@pytest.mark.parametrize("invalid", [None, {"type": "INVALID"}])
async def test_invalid_diagnosis_closes_resources(execution, invalid):
    invoke = execution.builder.return_value.ainvoke
    invoke.side_effect = None
    invoke.return_value = {
        "input": {"report_name": "report", "testcase_name": "My Test"},
        "result": invalid,
    }

    expected = runner.MissingDiagnosisError if invalid is None else ValueError
    with pytest.raises(expected):
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name="My Test"),
            settings=InvestigationConfig(
                application=_application(execution, "app")
            ),
        )

    execution.adapter.__aexit__.assert_awaited_once()


@pytest.mark.anyio
async def test_failed_selection_emits_no_later_milestones(execution):
    milestones = []
    with pytest.raises(ValueError, match="not found"):
        await runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name="Absent"),
            settings=InvestigationConfig(),
            on_milestone=milestones.append,
        )

    assert milestones == ["report_ready"]


@pytest.mark.anyio
async def test_concurrent_investigations_keep_resources_and_observers_separate(
    execution,
):
    adapters = []
    graphs = []
    contexts = []
    reached_invocation = asyncio.Event()
    complete = execution.builder.return_value.ainvoke.side_effect

    def inspector_factory(inspector_class):
        """Create a constructor returning fresh inspector doubles.

        Args:
            inspector_class (type): Inspector whose capability is retained.
        Returns:
            Callable: Constructor for invocation-local inspector doubles.
        """

        def construct(**kwargs):
            """Create an inspector with its real capability description.

            Args:
                **kwargs (Any): Inspector construction settings.
            Returns:
                MagicMock: Fresh inspector double.
            """
            inspector = MagicMock(spec=inspector_class)
            inspector.get_capability.side_effect = partial(
                inspector_class.get_capability, inspector
            )
            return inspector

        return construct

    for name, constructor in execution.constructors.items():
        constructor.side_effect = inspector_factory(
            execution.inspector_classes[name]
        )

    def open_mcp(**kwargs):
        """Create an independently managed MCP context.

        Args:
            **kwargs (Any): MCP connection settings.
        Returns:
            MagicMock: Fresh asynchronous context manager.
        """
        adapter = MagicMock()
        adapter.__aenter__ = AsyncMock(return_value=adapter)
        adapter.__aexit__ = AsyncMock(return_value=False)
        adapters.append(adapter)
        return adapter

    async def invoke(state, **kwargs):
        """Overlap both invocations before returning their own states.

        Args:
            state (GraphState): Invocation-local initial state.
            **kwargs (Any): Graph runtime arguments.
        Returns:
            dict: Completed graph output.
        """
        contexts.append(kwargs["context"])
        if len(contexts) == 2:
            reached_invocation.set()
        await asyncio.wait_for(reached_invocation.wait(), timeout=5)
        return await complete(state, **kwargs)

    def build(config, dependencies):
        """Create a graph double for one investigation.

        Args:
            config (InvestigationConfig): Invocation settings.
            dependencies (InvestigationDependencies): Created objects.
        Returns:
            MagicMock: Fresh graph double.
        """
        graph = MagicMock()
        graph.ainvoke = AsyncMock(side_effect=invoke)
        graphs.append(graph)
        return graph

    execution.mcp.side_effect = open_mcp
    execution.builder.side_effect = build
    runner.get_base_model.side_effect = lambda: GenericFakeChatModel(
        messages=iter([])
    )
    first_milestones = []
    second_milestones = []
    settings = InvestigationConfig(application=_application(execution, "app"))

    first, second = await asyncio.gather(
        runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(name="My Test"),
            settings=settings,
            metadata={"record": "first"},
            on_milestone=first_milestones.append,
        ),
        runner.execute_investigation(
            execution.path,
            runner.TestCaseSelector(run_id="case-run"),
            settings=settings,
            metadata={"record": "second"},
            on_milestone=second_milestones.append,
        ),
    )

    assert first is not second
    assert first.evidences is not second.evidences
    assert len(graphs) == len(adapters) == len(contexts) == 2
    assert contexts[0] is not contexts[1]
    assert contexts[0].inspection.report_inspector.resource is not (
        contexts[1].inspection.report_inspector.resource
    )
    assert contexts[0].inspection.report_inspector.resource.report is not (
        contexts[1].inspection.report_inspector.resource.report
    )
    configs = [call.args[1] for call in execution.builder.call_args_list]
    assert configs[0].find_evidence is not (configs[1].find_evidence)
    assert configs[0].find_evidence._inspectors.get("report") is not (
        configs[1].find_evidence._inspectors.get("report")
    )
    assert configs[0].find_evidence._inspectors.get("azure_dev_ops") is not (
        configs[1].find_evidence._inspectors.get("azure_dev_ops")
    )
    assert [graph.ainvoke.call_args.kwargs["config"] for graph in graphs] == [
        {"recursion_limit": 100, "metadata": {"record": "first"}},
        {"recursion_limit": 100, "metadata": {"record": "second"}},
    ]
    assert (
        first_milestones
        == second_milestones
        == [
            "report_ready",
            "testcase_ready",
            "context_ready",
            "mcp_ready",
            "graph_ready",
        ]
    )
    for adapter in adapters:
        adapter.__aexit__.assert_awaited_once()
