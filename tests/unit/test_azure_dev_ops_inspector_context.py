import json
from unittest.mock import AsyncMock, MagicMock

import pytest
from azure_dev_ops_helpers import make_context
from pydantic import ValidationError

from config import WorkItemConfig
from llms.agents.azure_dev_ops_inspector.agent import (
    AzureDevOpsInspectorAgent,
)
from llms.agents.azure_dev_ops_inspector.schema import (
    AzureDevOpsInspectorContext,
)
from llms.contracts import EvidenceRequest, InspectorInput


@pytest.mark.parametrize(
    "filters",
    [
        {"target_version": "6.1.x"},
        {"iteration_path": r"project\Sprint 1"},
        {
            "target_version": "6.1.x",
            "iteration_path": r"project\Sprint 1",
        },
    ],
)
def test_resource_preserves_scope(filters):
    context = make_context(
        "organization",
        "project",
        area_path=r"project\application",
        version_field="Custom.TargetVersion",
        **filters,
    )

    assert context.resource.scope.organization == "organization"
    assert context.resource.scope.project == "project"
    assert context.resource.scope.area_path == r"project\application"
    assert context.resource.scope.version_field == "Custom.TargetVersion"
    for name, value in filters.items():
        assert getattr(context.resource.scope, name) == value


@pytest.mark.parametrize(
    "filters",
    [{}],
)
def test_context_requires_a_search_filter(filters):
    with pytest.raises(ValidationError, match="target_version"):
        WorkItemConfig(
            organization="organization",
            project="project",
            area_path=r"project\application",
            **filters,
        )


@pytest.mark.parametrize("area_path", [None, "", "   "])
def test_context_rejects_invalid_area_path(area_path):
    with pytest.raises(ValidationError, match="area_path"):
        make_context(
            "organization",
            "project",
            area_path=area_path,
            target_version="6.1.x",
        )


def test_area_path_is_required_in_context_and_factory():
    with pytest.raises(ValidationError, match="area_path"):
        WorkItemConfig(
            organization="organization",
            project="project",
            target_version="6.1.x",
        )
    with pytest.raises(ValidationError, match="area_path"):
        make_context(
            "organization",
            "project",
            target_version="6.1.x",
        )


@pytest.mark.parametrize(
    "field", ["target_version", "iteration_path", "version_field"]
)
@pytest.mark.parametrize("value", ["", "   "])
def test_context_rejects_blank_filter_values(field, value):
    filters = {"target_version": "6.1.x", "version_field": "Custom.Version"}
    if field == "iteration_path":
        filters.pop("target_version")
    filters[field] = value

    with pytest.raises(ValidationError, match=field):
        make_context(
            "organization",
            "project",
            area_path=r"project\application",
            **filters,
        )


def test_context_trims_filter_whitespace_and_preserves_version_pattern():
    context = make_context(
        "organization",
        "project",
        area_path="  project\\application  ",
        target_version="  6.1.x  ",
        version_field="  Custom.Version  ",
    )

    assert context.resource.scope.area_path == r"project\application"
    assert context.resource.scope.target_version == "6.1.x"
    assert context.resource.scope.version_field == "Custom.Version"


@pytest.fixture
def inspector(mocker):
    mocker.patch("llms.agents.azure_dev_ops_inspector.agent.get_base_model")
    agent = AzureDevOpsInspectorAgent()
    mocker.patch.object(agent, "_build_graph")
    return agent


@pytest.mark.anyio
async def test_run_async_requires_context(inspector):
    with pytest.raises(ValueError, match="Context is required"):
        await inspector.run_async(MagicMock())
    inspector._build_graph.assert_not_called()


@pytest.mark.anyio
async def test_run_async_rejects_explicit_none_before_graph_initialization(
    inspector,
):
    with pytest.raises(ValueError, match="Context is required"):
        await inspector.run_async(MagicMock(), context=None)
    inspector._build_graph.assert_not_called()


def test_run_sync_rejects_missing_context(inspector):
    try:
        with pytest.raises(ValueError, match="Context is required"):
            inspector.run_sync(MagicMock())
        inspector._build_graph.assert_not_called()
    finally:
        if inspector._sync_runner is not None:
            inspector._sync_runner.close()


def test_run_sync_forwards_explicit_context(inspector):
    context = make_context(
        "organization",
        "project",
        area_path=r"project\application",
        target_version="6.1.x",
    )
    request = InspectorInput(
        evidence_request=EvidenceRequest[str](
            target="work items",
            objective="Find the expected notification text",
            preferred_types=[],
        ),
    )
    graph = inspector._build_graph.return_value
    graph.ainvoke = AsyncMock(
        return_value={"structured_response": {"status": "exhausted"}}
    )
    try:
        response = inspector.run_sync(request, context=context)
        assert response.status == "exhausted"
        assert graph.ainvoke.call_args.kwargs["context"] is context
    finally:
        if inspector._sync_runner is not None:
            inspector._sync_runner.close()


def test_prepare_input_does_not_duplicate_resource_data():
    request = InspectorInput(
        evidence_request=EvidenceRequest[str](
            target="work item",
            objective="Find mapping change",
            preferred_types=[],
        ),
    )
    prepared = AzureDevOpsInspectorAgent._prepare_input(request)
    message = json.loads(prepared["messages"][0].text)
    assert set(message) == {
        "evidence_request",
        "existing_azure_dev_ops_evidence_list",
    }


def test_context_references_resource_without_serializing_it():
    context = make_context(area_path="project", target_version="6.1.x")
    assert (
        AzureDevOpsInspectorAgent.make_context(context.resource).resource
        is context.resource
    )
    assert context.model_dump() == {}
    with pytest.raises(ValidationError):
        AzureDevOpsInspectorContext(resource=context.resource, project="other")
