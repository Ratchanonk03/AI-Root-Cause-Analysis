"""Verify report inspector context, lifecycle, and local tool execution."""

import asyncio
import json
from copy import deepcopy
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import AsyncMock

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from pydantic import Field, ValidationError

from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.agents.report_inspector.prompts.main import MAX_SEARCH_ATTEMPTS
from llms.contracts import EvidenceRequest, EvidenceResponse, InspectorInput
from resources.report_resources import ReportResources


@pytest.fixture
def context(report_resources):
    """Build an inspector context from the real parsed report.

    Args:
        report_resources (ReportResources): Parsed report resource.
    Returns:
        ReportInspectorContext: Target and focused failure context.
    """
    return ReportInspectorAgent.make_context(
        report_resources,
        "Case",
        "case-id",
        "case-run",
    )


@pytest.fixture
def inspection_request():
    """Provide a question requiring an earlier module.

    Returns:
        InspectorInput: A focused evidence request.
    """

    return InspectorInput(
        evidence_request=EvidenceRequest[str](
            target="report",
            objective="Find the requested Set value",
            preferred_types=[],
        )
    )


@pytest.fixture
def execution(mocker):
    """Mock model execution while retaining inspector preparation.

    Args:
        mocker (Any): Pytest mock fixture.
    Returns:
        SimpleNamespace: Inspector, model loader, and graph factory.
    """
    model = mocker.patch("llms.agents.report_inspector.agent.get_base_model")
    model.return_value.model_name = "gpt-4o"
    create = mocker.patch("llms.agents.report_inspector.agent.create_agent")
    create.return_value.invoke.return_value = {
        "structured_response": {"status": "exhausted"},
    }
    create.return_value.ainvoke = AsyncMock(
        return_value={
            "structured_response": EvidenceResponse(status="exhausted")
        },
    )
    inspector = ReportInspectorAgent()
    create.assert_not_called()
    return SimpleNamespace(inspector=inspector, model=model, create=create)


def test_context_contains_failure_view_and_rejects_mismatches(
    context, report_resources
):
    """Build failure context once and reject conflicting identities.

    Args:
        context (ReportInspectorContext): Target context.
        report_resources (ReportResources): Parsed report fixture.
    """
    assert context.failure_context["run_id"] == "case-run"
    assert (
        context.failure_context["failure_details"][0]["focus_log_index"] == 40
    )
    with pytest.raises(ValueError, match="differ"):
        ReportInspectorAgent.make_context(
            report_resources, "Wrong", "case-id", "case-run"
        )
    with pytest.raises(ValueError, match="absent"):
        ReportInspectorAgent.make_context(
            report_resources, "Case", "case-id", "missing"
        )


def test_sync_prepares_context_and_uses_resource_tools(
    execution, inspection_request, context
):
    """Pass focused context and register report-bound tools.

    Args:
        execution (SimpleNamespace): Mocked model and graph factory.
        inspection_request (InspectorInput): Evidence request.
        context (ReportInspectorContext): Target context.
    """
    result = execution.inspector.run_sync(
        inspection_request, context, {"tags": ["report"]}
    )
    assert result.status == "exhausted"
    invocation = execution.create.return_value.invoke.call_args
    payload = json.loads(invocation.args[0]["messages"][0].content)
    assert payload["failure_context"] == context.failure_context
    assert payload["existing_evidence_list"] == []
    tools = execution.create.call_args.kwargs["tools"]
    assert {tool.name for tool in tools} == {
        "list_report_testcases",
        "list_report_modules",
        "get_report_module",
        "get_log",
        "search_log",
    }
    assert (
        execution.create.call_args.kwargs["model"]
        is execution.model.return_value
    )
    assert MAX_SEARCH_ATTEMPTS > 0


@pytest.mark.anyio
async def test_repeated_calls_reuse_model_and_isolate_graphs(
    execution, inspection_request, context
):
    """Create invocation-local middleware without replacing the model.

    Args:
        execution (SimpleNamespace): Mocked model and graph factory.
        inspection_request (InspectorInput): Evidence request.
        context (ReportInspectorContext): Target context.
    """
    await execution.inspector.run_async(inspection_request, context)
    first = execution.create.call_args.kwargs
    await execution.inspector.run_async(inspection_request, context)
    second = execution.create.call_args.kwargs
    execution.model.assert_called_once()
    assert execution.create.call_count == 2
    assert first["tools"][0] is not second["tools"][0]
    assert first["middleware"][0] is not second["middleware"][0]
    assert not hasattr(execution.inspector, "compiled_graph")


@pytest.mark.anyio
async def test_missing_context_skips_graph_execution(
    execution, inspection_request
):
    """Fail before constructing a graph when context is missing.

    Args:
        execution (SimpleNamespace): Mocked model and graph factory.
        inspection_request (InspectorInput): Evidence request.
    """
    with pytest.raises(ValueError, match="Context is required"):
        execution.inspector.run_sync(inspection_request)
    with pytest.raises(ValueError, match="Context is required"):
        await execution.inspector.run_async(inspection_request)
    execution.create.assert_not_called()


def test_invalid_structured_output_is_rejected(
    execution, inspection_request, context
):
    """Retain structured-response validation at the public boundary.

    Args:
        execution (SimpleNamespace): Mocked model and graph factory.
        inspection_request (InspectorInput): Evidence request.
        context (ReportInspectorContext): Target context.
    """
    execution.create.return_value.invoke.return_value = {}
    with pytest.raises(ValueError, match="structured response"):
        execution.inspector.run_sync(inspection_request, context)
    with pytest.raises(ValidationError):
        execution.inspector._parse_response(
            {"structured_response": {"status": "bad"}}
        )


class NavigationModel(FakeMessagesListChatModel):
    """Run scripted tool requests through the real local agent loop."""

    model_name: str = "gpt-4o"
    requests: list[list[Any]] = Field(default_factory=list)

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Record the real tool results presented to the scripted model.

        Args:
            messages (Any): Conversation supplied by the agent.
            stop (Any, optional): Stop sequences. Defaults to None.
            run_manager (Any, optional): Callback manager. Defaults to None.
            **kwargs (Any): Model execution options.
        Returns:
            ChatResult: Next scripted response.
        """
        self.requests.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)

    def bind_tools(self, tools: Any, **kwargs: Any) -> Self:
        """Accept tool binding while keeping scripted responses.

        Args:
            tools (Any): Agent and response tools.
            **kwargs (Any): Binding options.
        Returns:
            Self: This local scripted model.
        """
        return self


@pytest.mark.anyio
async def test_agent_traces_failed_validation_to_earlier_action(
    mocker,
    inspection_request,
    context,
):
    """Read a successful update before returning its source-backed evidence.

    Args:
        mocker (Any): Pytest mock fixture.
        inspection_request (InspectorInput): Evidence request.
        context (ReportInspectorContext): Initial failure view.
    """
    finding = {
        "source": {
            "source_type": "log",
            "report_name": "Report",
            "testcase_run_id": "case-run",
            "module_run_id": "update-run",
            "log_index": 10,
        },
        "evidence_type": "log_message",
        "content": "Selecting Set 4",
    }
    model = NavigationModel(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_report_module",
                        "id": "read-update",
                        "args": {
                            "testcase_run_id": "case-run",
                            "module_run_id": "update-run",
                        },
                    }
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "status": "success",
                        "new_evidence_list": [finding],
                    }
                ),
            ),
        ]
    )
    mocker.patch(
        "llms.agents.report_inspector.agent.get_base_model",
        return_value=model,
    )
    result = await ReportInspectorAgent(max_model_calls=2).run_async(
        inspection_request, context
    )
    reads = [
        message
        for messages in model.requests
        for message in messages
        if isinstance(message, ToolMessage)
        and message.name == "get_report_module"
    ]
    assert len(reads) == 1
    assert json.loads(reads[0].content)["module"]["data"] == {
        "setSelectSet": "4"
    }
    assert result.new_evidence_list[0].source.module_run_id == "update-run"
    assert result.new_evidence_list[0].content == "Selecting Set 4"


class BoundReportModel(NavigationModel):
    """Answer from each invocation's actual report-tool response."""

    def _generate(
        self,
        messages: Any,
        stop: Any = None,
        run_manager: Any = None,
        **kwargs: Any,
    ) -> ChatResult:
        """Request a module, then cite its returned log.

        Args:
            messages (Any): Current invocation's conversation.
            stop (Any, optional): Stop sequences. Defaults to None.
            run_manager (Any, optional): Callback manager. Defaults to None.
            **kwargs (Any): Model execution options.
        Returns:
            ChatResult: Tool request or source-backed structured answer.
        """
        reads = [
            message
            for message in messages
            if isinstance(message, ToolMessage)
            and message.name == "get_report_module"
        ]
        if reads:
            entry = json.loads(reads[-1].content)["logs"][0]
            response = AIMessage(
                content=json.dumps(
                    {
                        "status": "success",
                        "new_evidence_list": [
                            {
                                "source": entry["source"],
                                "evidence_type": "log_message",
                                "content": entry["log"]["message"],
                            }
                        ],
                    }
                )
            )
        else:
            response = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "get_report_module",
                        "id": "read-update",
                        "args": {
                            "testcase_run_id": "case-run",
                            "module_run_id": "update-run",
                        },
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=response)])


@pytest.mark.anyio
async def test_concurrent_inspections_keep_reports_and_budgets_isolated(
    mocker,
    inspection_request,
    context,
    navigation_report,
):
    """Reuse a model while isolating report-bound tools and final-call limits.

    Args:
        mocker (Any): Pytest mock fixture.
        inspection_request (InspectorInput): Evidence question.
        context (ReportInspectorContext): Original target context.
        navigation_report (ReportModel): Original parsed report.
    """
    second_report = deepcopy(navigation_report)
    second_report.name = "Second report"
    second_report.testcases[0].modules[0].logs[0].message = "Selecting Set 9"
    second_context = ReportInspectorAgent.make_context(
        ReportResources(report=second_report),
        "Case",
        "case-id",
        "case-run",
    )
    model = BoundReportModel(responses=[])
    load_model = mocker.patch(
        "llms.agents.report_inspector.agent.get_base_model",
        return_value=model,
    )
    inspector = ReportInspectorAgent(max_model_calls=2)
    results = await asyncio.gather(
        inspector.run_async(inspection_request, context),
        inspector.run_async(inspection_request, second_context),
    )
    load_model.assert_called_once()
    assert [
        result.new_evidence_list[0].source.report_name for result in results
    ] == [
        "Report",
        "Second report",
    ]
    assert [result.new_evidence_list[0].content for result in results] == [
        "Selecting Set 4",
        "Selecting Set 9",
    ]
