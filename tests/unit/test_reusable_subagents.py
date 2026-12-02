import asyncio
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock

import pytest

from llms.agents.azure_dev_ops_inspector.agent import (
    AzureDevOpsInspectorAgent,
)
from llms.agents.code_inspector.agent import CodeInspectorAgent
from llms.contracts import InspectorInput


@pytest.mark.anyio
async def test_inspectors_borrow_one_adapter_without_entering_it(mocker):
    adapter = MagicMock()
    adapter.list_tools = AsyncMock(
        return_value=[
            SimpleNamespace(name=name)
            for name in [
                "search_workitem",
                "get_workitem_detail",
                "search_workitem_by_keyword",
            ]
        ]
    )
    for cls in [CodeInspectorAgent, AzureDevOpsInspectorAgent]:
        module = cls.__module__
        mocker.patch(
            module + ".get_base_model"
        ).return_value.model_name = "gpt-4o"
        mocker.patch(module + ".create_agent")
    code = CodeInspectorAgent(azure_dev_ops_mcp=adapter)
    azure = AzureDevOpsInspectorAgent()
    await code._get_graph()
    assert code.azure_dev_ops_mcp is adapter
    assert not hasattr(azure, "azure_dev_ops_mcp")
    assert adapter.list_tools.await_count == 1
    adapter.__aenter__.assert_not_called()
    adapter.__aexit__.assert_not_called()


@pytest.mark.anyio
async def test_concurrent_code_runs_overlap_without_mixing_requests(mocker):
    mocker.patch("llms.agents.code_inspector.agent.get_base_model")
    both_started = asyncio.Event()
    requests = []

    async def invoke(state, **kwargs):
        requests.append(state)
        if len(requests) == 2:
            both_started.set()
        await asyncio.wait_for(both_started.wait(), timeout=5)
        return {"structured_response": {"status": "exhausted"}}

    graph = MagicMock()
    graph.ainvoke = AsyncMock(side_effect=invoke)
    build = mocker.patch.object(
        CodeInspectorAgent, "_build_graph", return_value=graph
    )
    agent = CodeInspectorAgent(azure_dev_ops_mcp=MagicMock())
    await asyncio.gather(
        agent.run_async(
            InspectorInput(
                evidence_request={
                    "target": "repository",
                    "objective": "first",
                    "preferred_types": [],
                }
            )
        ),
        agent.run_async(
            InspectorInput(
                evidence_request={
                    "target": "repository",
                    "objective": "second",
                    "preferred_types": [],
                }
            )
        ),
    )
    build.assert_awaited_once()
    assert requests[0] is not requests[1]
    assert requests[0]["messages"] is not requests[1]["messages"]
    texts = [state["messages"][0].content[0]["text"] for state in requests]
    assert '"first"' in texts[0]
    assert '"second"' in texts[1]
