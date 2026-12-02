"""Prepare and execute one root-cause investigation."""

from collections.abc import Callable
from contextlib import AsyncExitStack
from pathlib import Path
from typing import Any, Literal, Self

from langchain_core.runnables import RunnableConfig
from pydantic import BaseModel, ConfigDict, Field, model_validator

from config import InvestigationConfig
from graphs.builder import InvestigationDependencies, build_graph
from graphs.reducers import reduce_evidences
from graphs.report_evidence import build_initial_report_evidence
from graphs.schemas import GraphContext, GraphState, Input
from llms.agents.azure_dev_ops_inspector.agent import (
    AzureDevOpsInspectorAgent,
)
from llms.agents.azure_dev_ops_inspector.schema import (
    AzureDevOpsInspectorContext,
)
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderContext,
)
from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.image_references import (
    get_testcase_image_references,
)
from llms.agents.image_inspector.schemas import ImageInspectorContext
from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.base_model import get_base_model
from parser.models.enums import Result
from parser.models.test_case import TestCase
from parser.models.test_report import TestReport
from parser.report_loader import load_report
from resources.azure_dev_ops.mcp import AzureDevOpsMCP
from resources.azure_dev_ops.resource import AzureDevOpsResources
from resources.graph_resources import Resource
from resources.report_resources import ReportResources

PROJECT_ROOT = Path(__file__).resolve().parents[2]

ExecutionMilestone = Literal[
    "report_ready",
    "testcase_ready",
    "context_ready",
    "mcp_ready",
    "graph_ready",
]


class MissingDiagnosisError(RuntimeError):
    """Indicate that graph execution returned no diagnosis."""


class TestCaseSelector(BaseModel):
    """Select a test case by exact name or execution ID."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        strict=True,
    )

    name: str | None = Field(
        default=None,
        description="Exact, case-sensitive test-case name.",
    )
    run_id: str | None = Field(
        default=None,
        description="Test-case execution ID.",
    )

    @model_validator(mode="after")
    def validate_selector(self) -> Self:
        """Require exactly one nonblank selector.

        Returns:
            Self: Validated test-case selector.
        Raises:
            ValueError: Both selectors, neither selector, or a blank
                selector is supplied.
        """
        if (self.name is None) == (self.run_id is None):
            raise ValueError("Provide exactly one of name or run_id.")

        value = self.name if self.name is not None else self.run_id
        if value is not None and not value.strip():
            raise ValueError("The test-case selector must not be blank.")

        return self


async def execute_investigation(
    report_path: Path,
    testcase: TestCaseSelector,
    *,
    settings: InvestigationConfig,
    report_name: str | None = None,
    report_id: str | None = None,
    metadata: dict[str, Any] | None = None,
    on_milestone: Callable[[ExecutionMilestone], None] | None = None,
) -> GraphState:
    """Load, prepare, and execute one root-cause investigation.

    Args:
        report_path (Path): Report file or JSON lookup directory.
        testcase (TestCaseSelector): Exact name or execution ID.
        settings (InvestigationConfig): Validated execution settings.
        report_name (str | None, optional): JSON filename stem required
            for directory lookup. Defaults to None.
        report_id (str | None, optional): Required report execution ID.
            Defaults to None.
        metadata (dict[str, Any] | None, optional): Graph invocation
            metadata. Defaults to None.
        on_milestone (Callable[[ExecutionMilestone], None] | None,
            optional): Synchronous setup observer. Defaults to None.
    Returns:
        GraphState: Validated completed state containing a diagnosis.
    Raises:
        OSError: A report or application configuration cannot be read.
        ValueError: Selection, configuration, or graph output is invalid.
        MissingDiagnosisError: Execution returns no diagnosis.
        Exception: A dependency or milestone callback fails.
    """
    report_path, report = load_report(
        report_path,
        report_name=report_name,
        report_id=report_id,
    )
    if on_milestone is not None:
        on_milestone("report_ready")

    target = _select_testcase(report, testcase)
    if on_milestone is not None:
        on_milestone("testcase_ready")

    lookup_path = report_path.parent
    initial_state = _build_initial_state(
        report_path,
        report,
        target,
        lookup_path=lookup_path,
    )

    devops_context = None
    devops_scope = None
    code_context = None
    if settings.application is not None:
        devops_scope = settings.application.work_items
        if settings.application.repository is not None:
            code_context = CodeInspectorContext.model_validate(
                settings.application.repository.model_dump(),
            )

    if settings.code_inspection == "enabled" and code_context is None:
        raise ValueError(
            "Code inspection is enabled, but code context fields are missing."
        )
    if settings.code_inspection == "disabled":
        code_context = None

    report_context = ReportInspectorAgent.make_context(
        resource=ReportResources(report=report),
        test_case_name=target.name,
        test_case_id=target.id,
        test_case_run_id=target.run_id,
    )
    image_context = ImageInspectorContext(
        lookup_path=str(lookup_path),
        report_name=report.name,
        test_case_name=target.name,
        test_case_id=target.id,
        test_case_run_id=target.run_id,
        image_references=get_testcase_image_references(target),
    )

    if on_milestone is not None:
        on_milestone("context_ready")

    async with AsyncExitStack() as resources:
        mcp = None
        if devops_scope is not None:
            mcp = await resources.enter_async_context(
                AzureDevOpsMCP(
                    organization=devops_scope.organization,
                )
            )
            devops_context = AzureDevOpsInspectorContext(
                resource=AzureDevOpsResources(
                    azure_dev_ops_mcp=mcp,
                    scope=devops_scope,
                ),
            )
            if on_milestone is not None:
                on_milestone("mcp_ready")

        report_inspector = ReportInspectorAgent(
            max_model_calls=settings.inspector_max_model_calls,
        )
        image_inspector = ImageInspectorAgent(
            max_model_calls=settings.inspector_max_model_calls,
        )
        devops_inspector = None
        code_inspector = None
        if devops_context is not None:
            devops_inspector = AzureDevOpsInspectorAgent(
                max_model_calls=settings.inspector_max_model_calls,
            )

        if code_context is not None:
            code_inspector = CodeInspectorAgent(
                azure_dev_ops_mcp=mcp,
                max_model_calls=settings.inspector_max_model_calls,
            )

        model = get_base_model()
        finder = EvidenceFinderAgent(
            model,
            report_inspector=report_inspector,
            image_inspector=image_inspector,
            code_inspector=code_inspector,
            azure_dev_ops_inspector=devops_inspector,
            max_model_calls=settings.max_model_calls,
        )
        inspection = finder.prepare_context(
            EvidenceFinderContext(
                report_inspector=report_context,
                image_inspector=image_context,
                code_inspector=code_context,
                azure_dev_ops_inspector=devops_context,
                remaining_turns=settings.evidence_turn_budget,
            ),
        )
        context = GraphContext(
            inspection=inspection,
            evidence_turn_budget=settings.evidence_turn_budget,
        )
        graph = build_graph(
            settings,
            InvestigationDependencies(
                extract_facts=model,
                update_hypotheses=model,
                identify_gap=model,
                finalize_root_cause=model,
                find_evidence=finder,
            ),
        )

        if on_milestone is not None:
            on_milestone("graph_ready")

        invocation_config: RunnableConfig = {
            "recursion_limit": settings.recursion_limit,
        }
        if metadata is not None:
            invocation_config["metadata"] = dict(metadata)

        output = await graph.ainvoke(
            initial_state,
            context=context,
            config=invocation_config,
        )
        final_state = GraphState.model_validate(output)
        if final_state.result is None:
            raise MissingDiagnosisError("The graph returned no diagnosis.")

        return final_state


def _select_testcase(
    report: TestReport,
    selector: TestCaseSelector,
) -> TestCase:
    """Select and validate a failed test case.

    Args:
        report (TestReport): Report containing candidate test cases.
        selector (TestCaseSelector): Exact name or execution ID.
    Returns:
        TestCase: Selected failed case containing failed modules.
    Raises:
        ValueError: No case matches, a name is ambiguous, or the selected
            case is unsuitable for investigation.
    """
    if selector.name is not None:
        matches = [
            candidate
            for candidate in report.testcases
            if candidate.name == selector.name
        ]
        if not matches:
            raise ValueError(f"Test case not found: {selector.name!r}.")
        if len(matches) > 1:
            raise ValueError(
                f"Multiple test cases have the name {selector.name!r}."
            )
        target = matches[0]
    else:
        target = report.get_testcase_by_run_id(selector.run_id)
        if target is None:
            raise ValueError(
                f"Test-case run ID not found: {selector.run_id!r}."
            )

    if target.result != Result.FAILED or not target.get_modules(Result.FAILED):
        raise ValueError(
            "Select a failed test case containing failed modules."
        )

    return target


def _build_initial_state(
    report_path: Path,
    report: TestReport,
    testcase: TestCase,
    *,
    lookup_path: Path,
) -> GraphState:
    """Register initial report evidence and resolved resource metadata.

    Args:
        report_path (Path): Source report path.
        report (TestReport): Parsed report containing the target.
        testcase (TestCase): Selected failed test case.
        lookup_path (Path): Directory containing report resources.
    Returns:
        GraphState: Initial state with evidence awaiting extraction.
    Raises:
        ValueError: The case is not failed or has no failed modules.
    """
    if testcase.result != Result.FAILED or not testcase.get_modules(
        Result.FAILED
    ):
        raise ValueError(
            "Select a failed test case containing failed modules."
        )

    items = build_initial_report_evidence(report, testcase)
    evidences = reduce_evidences(
        {},
        {str(item.id): item for item in items},
    )
    selectors = {
        "report_name": report.name,
        "report_id": report.id or None,
        "testcase_name": testcase.name,
        "testcase_id": testcase.id or None,
        "testcase_run_id": testcase.run_id or None,
    }
    return GraphState(
        input=Input(**selectors),
        resource=Resource(
            **selectors,
            report_path=str(report_path.expanduser().resolve()),
            lookup_path=str(lookup_path.expanduser().resolve()),
        ),
        evidences=evidences,
        pending_evidence_ids=[item.id for item in evidences.values()],
    )
