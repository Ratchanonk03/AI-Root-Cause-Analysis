import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest
from langchain.messages import ToolMessage
from langchain_core.tools import StructuredTool

from llms.agents.base_agent import BaseAgent
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.agents.code_inspector.schemas import CodeInspectorContext
from llms.agents.report_inspector.agent import ReportInspectorAgent
from llms.agents.report_inspector.prompts.main import MAX_SEARCH_ATTEMPTS
from llms.contracts import EvidenceResponse, InspectorInput
from llms.middlewares import ToolOutputMaxMiddleware


@pytest.mark.parametrize("agent_class", [CodeInspectorAgent])
@pytest.mark.anyio
async def test_inspector_reuses_graph_and_forwards_context(
    agent_class, mocker
):
    module = agent_class.__module__
    mocker.patch(module + ".get_base_model")
    graph = MagicMock()
    response = EvidenceResponse(status="exhausted")
    graph.ainvoke = AsyncMock(
        return_value={"structured_response": response.model_dump(mode="json")}
    )
    build = mocker.patch.object(
        agent_class, "_build_graph", new_callable=AsyncMock, return_value=graph
    )
    inspector = agent_class(azure_dev_ops_mcp=MagicMock())
    assert isinstance(inspector, BaseAgent)
    input = InspectorInput(
        evidence_request={
            "target": "repository",
            "objective": "Inspect source",
            "preferred_types": [],
        }
    )
    context = CodeInspectorContext(
        target_organization="org",
        target_project="Ranorex",
        repo_path="ShopDemo.Tests",
        branch="master",
        commit_hash="515bf93cc3e36c788cc45b4e75f2c6582684813d",
    )
    config = {"tags": ["unit"]}
    assert (
        await inspector.run_async(input, context=context, config=config)
        == response
    )
    assert (
        await inspector.run_async(input, context=context, config=config)
        == response
    )
    assert build.await_count == 1
    assert graph.ainvoke.call_args.kwargs == {
        "context": context,
        "config": config,
    }
    request = json.loads(
        graph.ainvoke.call_args.args[0]["messages"][0].content[0]["text"]
    )
    assert request["repository_scope"]["commit_hash"] == context.commit_hash
    assert request == {
        "evidence_request": {
            "target": "repository",
            "objective": "Inspect source",
            "preferred_types": [],
        },
        "existing_list": [],
        "repository_scope": context.model_dump(mode="json"),
    }


@pytest.mark.parametrize("agent_class", [CodeInspectorAgent])
@pytest.mark.anyio
async def test_sync_rejects_running_event_loop(agent_class, mocker):
    mocker.patch(agent_class.__module__ + ".get_base_model")
    agent = agent_class(azure_dev_ops_mcp=MagicMock())
    with pytest.raises(RuntimeError, match="run_async"):
        agent.run_sync(None)


@pytest.mark.parametrize("agent_class", [CodeInspectorAgent])
@pytest.mark.anyio
async def test_inspector_build_preserves_toolsets_and_response_format(
    agent_class, mocker
):
    module = agent_class.__module__
    model = mocker.patch(module + ".get_base_model").return_value
    model.model_name = "gpt-4o"
    adapter = MagicMock()
    focused_tools = [
        StructuredTool(
            name=name,
            description="Test tool",
            args_schema={"type": "object", "properties": {}},
            coroutine=AsyncMock(return_value="result"),
        )
        for name in [
            "search_workitem",
            "get_workitem_detail",
            "search_workitem_by_keyword",
            "search_code",
            "repo_file",
            "search_wiki",
            "wiki",
        ]
    ]
    load_tools = adapter.list_tools = AsyncMock(return_value=focused_tools)
    create = mocker.patch(module + ".create_agent")
    inspector = agent_class(azure_dev_ops_mcp=adapter)
    graph = await inspector._build_graph()
    assert graph is create.return_value
    assert create.call_args.kwargs["model"] is inspector.model
    assert create.call_args.kwargs["tools"] == inspector.tools
    assert create.call_args.kwargs["middleware"] is inspector.middlewares
    assert create.call_args.kwargs["system_prompt"] == inspector.prompt
    assert "at most 20 tool calls" in inspector.prompt
    for middleware in inspector.middlewares:
        if callable(getattr(middleware, "as_prompt", None)):
            assert middleware.as_prompt() in inspector.prompt
    output_limit = next(
        item
        for item in inspector.middlewares
        if isinstance(item, ToolOutputMaxMiddleware)
    )
    assert output_limit.max_tokens == 30_000
    assert output_limit.exception_mode == "return"
    expected = ["core", "search", "repositories"]
    assert load_tools.await_count == 1
    assert load_tools.call_args.kwargs["toolsets"] == expected
    assert load_tools.call_args.kwargs["read_only"] is True
    assert "wrappers" not in load_tools.call_args.kwargs
    names = {tool.name for tool in inspector.tools}
    assert names == {"search_code", "repo_file"}


def test_report_limits_and_requirements_are_injected(mocker, report_resources):
    mocker.patch(
        "llms.agents.report_inspector.agent.get_base_model"
    ).return_value.model_name = "gpt-4o"
    create = mocker.patch("llms.agents.report_inspector.agent.create_agent")
    agent = ReportInspectorAgent()
    create.assert_not_called()
    context = agent.make_context(
        report_resources,
        "Case",
        "case-id",
        "case-run",
    )
    agent._build_graph(context)
    middlewares = create.call_args.kwargs["middleware"]
    prompt = create.call_args.kwargs["system_prompt"]
    assert f"at most {MAX_SEARCH_ATTEMPTS} times" in prompt
    for middleware in middlewares:
        if callable(getattr(middleware, "as_prompt", None)):
            assert middleware.as_prompt() in prompt
    output_limit = next(
        item
        for item in middlewares
        if isinstance(item, ToolOutputMaxMiddleware)
    )
    assert output_limit.exception_mode == "return"
    assert output_limit.max_tokens == 30_000


def test_oversized_tool_output_returns_error_message():
    middleware = ToolOutputMaxMiddleware(
        "gpt-4o", max_tokens=1, exception_mode="return"
    )
    request = SimpleNamespace(
        tool_call={
            "id": "call",
            "name": "search",
            "args": {},
            "type": "tool_call",
        },
        runtime=None,
    )
    response = ToolMessage(
        content="Too many words to fit within one token", tool_call_id="call"
    )
    result = middleware.wrap_tool_call(request, lambda _: response)
    assert result.status == "error"
    assert result.tool_call_id == "call"
    assert "maximum token limit" in result.content


@pytest.mark.parametrize("agent_class", [CodeInspectorAgent])
@pytest.mark.anyio
async def test_concurrent_initialization_builds_once(agent_class, mocker):
    import asyncio

    mocker.patch(agent_class.__module__ + ".get_base_model")
    entered = asyncio.Event()
    release = asyncio.Event()
    graph = MagicMock()

    async def build_graph():
        entered.set()
        await release.wait()
        return graph

    build = mocker.patch.object(
        agent_class, "_build_graph", side_effect=build_graph
    )
    agent = agent_class(azure_dev_ops_mcp=MagicMock())
    first = asyncio.create_task(agent._get_graph())
    await entered.wait()
    second = asyncio.create_task(agent._get_graph())
    release.set()
    assert await asyncio.gather(first, second) == [graph, graph]
    build.assert_awaited_once()


@pytest.mark.parametrize("agent_class", [CodeInspectorAgent])
@pytest.mark.anyio
async def test_initialization_failure_can_retry(agent_class, mocker):
    mocker.patch(agent_class.__module__ + ".get_base_model")
    graph = MagicMock()
    build = mocker.patch.object(
        agent_class, "_build_graph", side_effect=[ValueError("failed"), graph]
    )
    agent = agent_class(azure_dev_ops_mcp=MagicMock())
    with pytest.raises(ValueError, match="failed"):
        await agent._get_graph()
    assert agent.compiled_graph is None
    assert await agent._get_graph() is graph
    assert build.await_count == 2
