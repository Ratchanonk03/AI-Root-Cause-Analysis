"""Check configured inspector descriptions without initializing agents."""

from unittest.mock import MagicMock

import pytest
from azure_dev_ops_helpers import make_context as _make_devops_context
from langchain_core.language_models.chat_models import BaseChatModel
from pydantic import ValidationError

from graphs.schemas import GraphContext
from graphs.schemas import InspectorCapability as PublicCapability
from graphs.schemas import InspectorName as PublicInspectorName
from graphs.schemas.graph_context import (
    InspectorCapability as LegacyCapability,
)
from graphs.schemas.inspection_attempt import InspectorName as LegacyName
from llms.agents.azure_dev_ops_inspector.agent import (
    AzureDevOpsInspectorAgent,
)
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.evidence_finder import (
    EvidenceFinderAgent,
    EvidenceFinderContext,
)
from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.schemas import ImageInspectorContext
from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.agents.report_inspector.schemas import ReportInspectorContext
from llms.inspector_capability import InspectorCapability, InspectorName
from parser.models.test_report import TestReport as ReportModel
from resources.report_resources import ReportResources

INSPECTOR_CLASSES = {
    "report": ReportInspectorAgent,
    "image": ImageInspectorAgent,
    "code": CodeInspectorAgent,
    "azure_dev_ops": AzureDevOpsInspectorAgent,
}


@pytest.fixture
def contexts() -> dict:
    """Provide inspector contexts with explicit scopes.

    Returns:
        dict: Contexts keyed by their inspector names.
    """
    report = ReportModel()
    report.name = "Selected report"
    report.id = "report-1"
    return {
        "report": ReportInspectorContext(
            resource=ReportResources(
                report=report,
            ),
            test_case_name="Selected testcase",
            test_case_id="case-1",
            test_case_run_id="run-1",
            failure_context={},
        ),
        "image": ImageInspectorContext(
            lookup_path="reports/screenshots",
            report_name="Selected report",
            test_case_name="Selected testcase",
            test_case_id="case-1",
            test_case_run_id="run-1",
            failure_context={},
        ),
        "code": CodeInspectorContext(
            target_organization="org-1",
            target_project="project-1",
            repo_path="repo-1",
            branch="release-1",
            commit_hash="abc123",
        ),
        "azure_dev_ops": _make_devops_context(
            organization="org-1",
            project="project-1",
            app_name="App-1",
            area_path="project-1/application",
            target_version="6.1.x",
            iteration_path="project-1/release-1",
            version_field="Custom.TargetVersion",
        ),
    }


def test_legacy_imports_reexport_shared_definitions():
    assert PublicCapability is InspectorCapability
    assert LegacyCapability is InspectorCapability
    assert PublicInspectorName is InspectorName
    assert LegacyName is InspectorName


@pytest.mark.parametrize("name", INSPECTOR_CLASSES)
def test_missing_context_reports_unconfigured_access(name):
    inspector = object.__new__(INSPECTOR_CLASSES[name])

    implicit = inspector.get_capability()
    explicit = inspector.get_capability(None)

    assert implicit == explicit
    assert implicit.inspector == name
    assert implicit.available is False
    assert implicit.scope
    assert "context is not configured" in implicit.unavailable_reason
    assert vars(inspector) == {}


@pytest.mark.parametrize(
    "name,expected_parts",
    [
        (
            "report",
            [
                "Inspect parsed report logs",
                "Report: Selected report",
                "report ID: report-1",
                "testcase: Selected testcase",
                "testcase ID: case-1",
                "execution: run-1",
            ],
        ),
        (
            "image",
            [
                "inspect report screenshots",
                "Lookup directory: reports/screenshots",
                "report: Selected report",
                "testcase: Selected testcase",
                "testcase ID: case-1",
                "execution: run-1",
            ],
        ),
        (
            "code",
            [
                "inspect repository code",
                "Organization: org-1",
                "project: project-1",
                "repository: repo-1",
                "branch: release-1",
                "Commit: abc123",
            ],
        ),
        (
            "azure_dev_ops",
            [
                "Inspect Azure DevOps work items",
                "Organization: org-1",
                "project: project-1",
                "work-item area: project-1/application",
                "Target version: 6.1.x",
                "version field: Custom.TargetVersion",
                "Iteration: project-1/release-1",
            ],
        ),
    ],
)
def test_capability_describes_configured_scope(name, expected_parts, contexts):
    inspector = object.__new__(INSPECTOR_CLASSES[name])

    capability = inspector.get_capability(contexts[name])

    assert capability.inspector == name
    assert capability.available is True
    assert capability.unavailable_reason is None
    for part in expected_parts:
        assert part in capability.scope
    assert vars(inspector) == {}


@pytest.mark.parametrize("name", INSPECTOR_CLASSES)
@pytest.mark.parametrize("invalid", [{}, {"unexpected": True}, "invalid"])
def test_invalid_context_is_rejected(name, invalid):
    inspector = object.__new__(INSPECTOR_CLASSES[name])

    with pytest.raises(ValidationError):
        inspector.get_capability(invalid)


@pytest.mark.parametrize("name", INSPECTOR_CLASSES)
def test_another_inspectors_context_is_rejected(name, contexts):
    inspector = object.__new__(INSPECTOR_CLASSES[name])
    other = "image" if name != "image" else "code"

    with pytest.raises(ValidationError):
        inspector.get_capability(contexts[other])


def test_reused_code_inspector_does_not_retain_previous_scope(contexts):
    inspector = object.__new__(CodeInspectorAgent)
    first_context = contexts["code"]
    second_context = first_context.model_copy(
        update={
            "repo_path": "repo-2",
            "branch": "release-2",
            "commit_hash": None,
        }
    )

    first = inspector.get_capability(first_context)
    second = inspector.get_capability(second_context)
    missing = inspector.get_capability()

    assert "repository: repo-1" in first.scope
    assert "repository: repo-2" in second.scope
    assert "branch: release-2" in second.scope
    assert "repo-1" not in second.scope
    assert "Commit:" not in second.scope
    assert missing.available is False
    assert first_context.repo_path == "repo-1"
    assert vars(inspector) == {}


@pytest.mark.parametrize(
    "filters,expected,absent",
    [
        (
            {"target_version": None, "app_name": None},
            "Iteration: project-1/release-1",
            ["Target version:", "version field:", "Application:"],
        ),
        (
            {"iteration_path": None},
            "Target version: 6.1.x",
            ["Iteration:"],
        ),
    ],
)
def test_devops_scope_omits_unconfigured_filters(
    filters,
    expected,
    absent,
    contexts,
):
    inspector = object.__new__(AzureDevOpsInspectorAgent)
    context = _make_devops_context(
        **{
            **contexts["azure_dev_ops"].resource.scope.model_dump(),
            **filters,
        }
    )

    capability = inspector.get_capability(context)

    assert expected in capability.scope
    for label in absent:
        assert label not in capability.scope


def test_report_capability_does_not_search_or_load_agent(contexts, mocker):
    inspector = object.__new__(ReportInspectorAgent)
    context = contexts["report"]
    search = mocker.spy(ReportResources, "search")
    inspector.get_capability(context)

    search.assert_not_called()
    assert vars(inspector) == {}


def test_generated_capabilities_populate_graph_context(contexts):
    finder = EvidenceFinderAgent(
        MagicMock(spec=BaseChatModel),
        **{
            f"{name}_inspector": object.__new__(inspector_class)
            for name, inspector_class in INSPECTOR_CLASSES.items()
        },
    )
    prepared = finder.prepare_context(
        EvidenceFinderContext(
            remaining_turns=1,
            **{f"{name}_inspector": value for name, value in contexts.items()},
        )
    )
    context = GraphContext(inspection=prepared)

    assert {item.inspector for item in context.inspector_capabilities} == {
        "report",
        "image",
        "code",
        "azure_dev_ops",
    }
    assert all(item.available for item in context.inspector_capabilities)
