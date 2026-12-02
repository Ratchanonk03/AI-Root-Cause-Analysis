"""Build prepared inspection contexts for isolated graph-node tests."""

from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

from langchain_core.language_models.chat_models import BaseChatModel

from graphs.schemas.graph_context import GraphContext
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderContext,
)
from llms.agents.image_inspector.schemas import ImageInspectorContext
from llms.agents.report_inspector.schemas import ReportInspectorContext
from llms.contracts import EvidenceResponse
from llms.inspector_capability import InspectorCapability
from parser.models.test_report import TestReport
from resources.report_resources import ReportResources


def make_graph_context(
    inspector_capabilities=(),
    *,
    evidence_turn_budget=3,
    finder=None,
    **contexts,
):
    """Prepare real configuration around controlled inspector adapters.

    Args:
        inspector_capabilities (Sequence[InspectorCapability], optional):
            Descriptions returned by test adapters. Defaults to ().
        evidence_turn_budget (int, optional): Graph allowance. Defaults to 3.
        finder (EvidenceFinderAgent | None, optional): Actual graph finder.
            Defaults to None.
        **contexts (Any): Named typed inspector contexts.
    Returns:
        GraphContext: Prepared configuration using the production interface.
    """
    agents = {}
    for value in inspector_capabilities:
        capability = InspectorCapability.model_validate(value)
        name = capability.inspector
        field = f"{name}_inspector"
        if capability.available and field not in contexts:
            if name == "code":
                contexts[field] = CodeInspectorContext(
                    target_organization="org",
                    target_project="project",
                    repo_path="repository",
                    branch="release",
                )
            elif name == "image":
                contexts[field] = ImageInspectorContext(
                    lookup_path="screenshots",
                    report_name="report",
                    test_case_name="case",
                    test_case_id="case",
                    test_case_run_id="run",
                )
            elif name == "report":
                contexts[field] = ReportInspectorContext(
                    resource=ReportResources(report=TestReport()),
                    test_case_name="case",
                    test_case_id="case",
                    test_case_run_id="run",
                    failure_context={},
                )
            else:
                from azure_dev_ops_helpers import make_context

                contexts[field] = make_context(
                    area_path="project/app", target_version="1.0"
                )
        agents[field] = SimpleNamespace(
            max_model_calls=6,
            get_capability=lambda context, value=capability: value,
            run_async=AsyncMock(
                return_value=EvidenceResponse(status="exhausted"),
            ),
        )
    if finder is None:
        finder = EvidenceFinderAgent(
            MagicMock(spec=BaseChatModel),
            **agents,
        )
    inspection = finder.prepare_context(
        EvidenceFinderContext(remaining_turns=0, **contexts),
    )
    return GraphContext(
        inspection=inspection,
        evidence_turn_budget=evidence_turn_budget,
    )
