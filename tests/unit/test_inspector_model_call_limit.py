"""Exercise inspector budgets through real local agent loops."""

import asyncio
import importlib
import json
from types import SimpleNamespace
from typing import Any, Self
from unittest.mock import AsyncMock

import pytest
from langchain.agents import create_agent
from langchain.agents.middleware.model_call_limit import (
    ModelCallLimitExceededError,
)
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain.agents.structured_output import ToolStrategy
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, SystemMessage, ToolMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.tools import StructuredTool, tool
from pydantic import Field

from llms.contracts import EvidenceResponse, InspectorInput
from llms.middlewares.inspector_model_call_limit import (
    FINAL_RESPONSE_INSTRUCTION,
    _InspectorModelCallLimitMiddleware,
)


class BudgetModel(FakeMessagesListChatModel):
    """Keep investigating until the bound tools require finalization."""

    bound_names: list[str] = Field(default_factory=list)
    requests: list[Any] = Field(default_factory=list)
    finish_early: bool = False
    finish_after_lookups: int | None = None
    invalid_final: bool = False
    ignore_final: bool = False

    def bind_tools(self, tools: list[Any], **kwargs: Any) -> Self:
        """Bind tools without sharing invocation-specific tool choices.

        Args:
            tools (list[Any]): Inspection and structured-response tools.
            **kwargs (Any): Additional model binding settings.

        Returns:
            Self: A shallow copy sharing only the recorded requests.
        """
        names = [
            item.name if hasattr(item, "name") else item["function"]["name"]
            for item in tools
        ]
        return self.model_copy(update={"bound_names": names})

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.requests.append((list(self.bound_names), list(messages)))
        if self.finish_after_lookups is not None:
            self.finish_early = (
                sum(
                    isinstance(item, ToolMessage) and item.name == "lookup"
                    for item in messages
                )
                >= self.finish_after_lookups
            )
        if (
            "lookup" in self.bound_names and not self.finish_early
        ) or self.ignore_final:
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "lookup",
                        "args": {},
                        "id": f"lookup-{len(messages)}",
                    }
                ],
            )
        else:
            found = any(
                isinstance(item, ToolMessage) and item.name == "lookup"
                for item in messages
            )
            evidence = {
                "source": {
                    "source_type": "log",
                    "module_run_id": "module-1",
                },
                "evidence_type": "log_message",
                "content": "Verified finding",
            }
            message = AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "EvidenceResponse",
                        "args": {
                            "status": (
                                "invalid"
                                if self.invalid_final
                                else "partial"
                                if found
                                else "exhausted"
                            ),
                            "new_evidence_list": [evidence] if found else [],
                            "limitations": ["Model-call budget reached."],
                        },
                        "id": "response",
                    }
                ],
            )
        return ChatResult(generations=[ChatGeneration(message=message)])


def make_agent(limit: int, **model_options: Any):
    """Create a local agent whose model repeatedly requests inspection.

    Args:
        limit (int): Allowed model turns per invocation.
        **model_options (Any): Scripted model behavior overrides.

    Returns:
        tuple: Compiled agent, scripted model, and executed lookups.
    """
    executions = []

    @tool
    def lookup() -> str:
        """Return a verified observation.

        Returns:
            str: The observed finding.
        """
        executions.append("lookup")
        return "Verified finding"

    model = BudgetModel(responses=[], **model_options)
    agent = create_agent(
        model,
        tools=[lookup],
        system_prompt="Inspect the supplied report.",
        response_format=ToolStrategy(EvidenceResponse),
        middleware=[_InspectorModelCallLimitMiddleware(limit)],
    )
    return agent, model, executions


@pytest.mark.anyio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("limit", [1, 2, 6])
async def test_budget_reserves_final_response(limit, asynchronous):
    agent, model, executions = make_agent(limit)
    inputs = {"messages": [{"role": "user", "content": "Inspect"}]}
    if asynchronous:
        result = await agent.ainvoke(inputs)
    else:
        result = agent.invoke(inputs)

    response = result["structured_response"]
    assert len(model.requests) == limit
    assert len(executions) == limit - 1
    assert model.requests[-1][0] == ["EvidenceResponse"]
    assert FINAL_RESPONSE_INSTRUCTION in model.requests[-1][1][0].content
    assert response.status == ("partial" if executions else "exhausted")
    if executions:
        assert response.new_evidence_list[0].content == "Verified finding"


@pytest.mark.anyio
@pytest.mark.parametrize("asynchronous", [False, True])
async def test_early_response_does_not_spend_remaining_budget(asynchronous):
    agent, model, executions = make_agent(6, finish_early=True)
    inputs = {"messages": [{"role": "user", "content": "Inspect"}]}
    if asynchronous:
        result = await agent.ainvoke(inputs)
    else:
        result = agent.invoke(inputs)

    assert result["structured_response"].status == "exhausted"
    assert len(model.requests) == 1
    assert not executions


@pytest.mark.anyio
@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("failure", ["invalid_final", "ignore_final"])
async def test_invalid_final_response_cannot_retry_or_run_tools(
    asynchronous,
    failure,
):
    agent, model, executions = make_agent(2, **{failure: True})
    inputs = {"messages": [{"role": "user", "content": "Inspect"}]}
    with pytest.raises(ModelCallLimitExceededError):
        if asynchronous:
            await agent.ainvoke(inputs)
        else:
            agent.invoke(inputs)

    assert len(model.requests) == 2
    assert len(executions) == 1


@pytest.mark.anyio
@pytest.mark.parametrize("concurrent", [False, True])
async def test_budget_is_isolated_between_invocations(concurrent):
    agent, model, executions = make_agent(3)
    inputs = {"messages": [{"role": "user", "content": "Inspect"}]}
    if concurrent:
        results = await asyncio.gather(
            agent.ainvoke(inputs),
            agent.ainvoke(inputs),
        )
    else:
        results = [await agent.ainvoke(inputs), await agent.ainvoke(inputs)]

    assert all(
        item["structured_response"].status == "partial" for item in results
    )
    assert len(model.requests) == 6
    assert len(executions) == 4


@pytest.mark.parametrize("limit", [0, -1, True, False, 1.5, "6", None])
def test_invalid_model_call_limits_are_rejected(limit):
    with pytest.raises(ValueError, match="positive integer"):
        _InspectorModelCallLimitMiddleware(limit)


@pytest.mark.parametrize(
    "system",
    [None, "Original", [{"type": "text", "text": "Original"}]],
)
def test_finalization_preserves_system_content_and_response_format(system):
    middleware = _InspectorModelCallLimitMiddleware(1)
    original_system = None if system is None else SystemMessage(content=system)
    response_format = ToolStrategy(EvidenceResponse)
    request = ModelRequest(
        model=BudgetModel(responses=[]),
        messages=[],
        system_message=original_system,
        response_format=response_format,
    )
    captured = []

    def handler(prepared):
        captured.append(prepared)
        return ModelResponse(
            result=[],
            structured_response=EvidenceResponse(status="exhausted"),
        )

    middleware.wrap_model_call(request, handler)

    assert captured[0].response_format is response_format
    assert FINAL_RESPONSE_INSTRUCTION in json.dumps(
        captured[0].system_message.content
    )
    if system is not None:
        assert "Original" in json.dumps(captured[0].system_message.content)
        assert original_system.content == system


INSPECTORS = [
    ("report_inspector", "ReportInspectorAgent"),
    ("image_inspector", "ImageInspectorAgent"),
    ("code_inspector", "CodeInspectorAgent"),
    ("azure_dev_ops_inspector", "AzureDevOpsInspectorAgent"),
]


@pytest.mark.parametrize("module_name,class_name", INSPECTORS)
@pytest.mark.parametrize("limit", [0, -1, True, 1.5, "6", None])
def test_inspector_rejects_invalid_limit_before_model_creation(
    mocker,
    module_name,
    class_name,
    limit,
):
    module = importlib.import_module(f"llms.agents.{module_name}.agent")
    model = mocker.patch.object(module, "get_base_model")
    kwargs = {"max_model_calls": limit}
    if module_name == "code_inspector":
        kwargs["azure_dev_ops_mcp"] = mocker.Mock()

    with pytest.raises(ValueError, match="positive integer"):
        getattr(module, class_name)(**kwargs)

    model.assert_not_called()


@pytest.mark.anyio
@pytest.mark.parametrize("module_name,class_name", INSPECTORS)
@pytest.mark.parametrize("limit", [None, 4])
async def test_inspector_installs_default_or_configured_budget(
    mocker,
    module_name,
    class_name,
    limit,
    report_resources,
):
    module = importlib.import_module(f"llms.agents.{module_name}.agent")
    model = mocker.patch.object(module, "get_base_model")
    model.return_value.model_name = "gpt-4o"
    create = mocker.patch.object(module, "create_agent")
    kwargs = {} if limit is None else {"max_model_calls": limit}
    lazy = module_name == "code_inspector"
    if lazy:
        kwargs["azure_dev_ops_mcp"] = SimpleNamespace(
            list_tools=AsyncMock(
                return_value=[
                    StructuredTool(
                        name=name,
                        description="Test source tool",
                        args_schema={"type": "object", "properties": {}},
                        coroutine=AsyncMock(return_value="result"),
                    )
                    for name in (
                        "search_code",
                        "get_workitem_detail",
                        "search_workitem_by_keyword",
                    )
                ]
            )
        )
    inspector = getattr(module, class_name)(**kwargs)
    if lazy:
        await inspector._get_graph()
    elif module_name == "report_inspector":
        context = inspector.make_context(
            report_resources,
            "Case",
            "case-id",
            "case-run",
        )
        inspector._build_graph(context)

    if module_name == "azure_dev_ops_inspector":
        from azure_dev_ops_helpers import make_context

        from llms.agents.azure_dev_ops_inspector.review import (
            _WorkItemReview,
        )

        context = make_context(area_path="project", target_version="6.1.x")
        snapshot = await context.resource.prepare()
        review = _WorkItemReview(
            context.resource,
            InspectorInput(
                evidence_request={
                    "target": "work item",
                    "objective": "Find specification",
                    "preferred_types": [],
                }
            ),
            snapshot,
            await context.resource.get_page(1),
        )
        inspector._build_graph(review)
    middleware = next(
        item
        for item in create.call_args.kwargs["middleware"]
        if isinstance(item, _InspectorModelCallLimitMiddleware)
    )
    assert isinstance(middleware, _InspectorModelCallLimitMiddleware)
    assert middleware.run_limit == (6 if limit is None else limit)
