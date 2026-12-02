import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from fastmcp import FastMCP
from langchain.mcp import MCPAdapter
from langchain.messages import ToolMessage
from langchain_core.tools import StructuredTool, ToolException
from pydantic import BaseModel
from pydantic.v1 import BaseModel as BaseModelV1

import resources.azure_dev_ops.mcp as module
from llms.agents.code_inspector.tools import CodeSearchWrapper


@pytest.fixture
def adapter_factory(mocker):
    mocker.patch.object(module, "_validate_auth_method")
    mocker.patch.object(module.shutil, "which", return_value="npx.cmd")

    def create(**kwargs):
        return module.AzureDevOpsMCP(organization="organization", **kwargs)

    return create


def make_tool(name, actions=None, response_format="content"):
    properties = {}
    if actions is not None:
        properties["action"] = {"type": "string", "enum": actions}
    return StructuredTool(
        name=name,
        description="Test tool",
        args_schema={"type": "object", "properties": properties},
        coroutine=AsyncMock(return_value="result"),
        response_format=response_format,
    )


def test_constructor_enables_every_server_toolset(adapter_factory, mocker):
    transport = mocker.patch.object(module, "StdioTransport")
    mocker.patch.object(MCPAdapter, "__init__", return_value=None)
    adapter_factory()
    assert transport.call_args.kwargs == {
        "command": "npx.cmd",
        "args": [
            "-y",
            "@azure-devops/mcp",
            "organization",
            "--authentication",
            "azcli",
            "-d",
            "all",
        ],
        "keep_alive": False,
        "log_file": None,
    }


def test_constructor_forwards_log_file(adapter_factory, mocker, tmp_path):
    transport = mocker.patch.object(module, "StdioTransport")
    mocker.patch.object(MCPAdapter, "__init__", return_value=None)
    log_file = tmp_path / "mcp.log"

    adapter_factory(log_file=log_file)

    assert transport.call_args.kwargs["log_file"] == log_file


def test_constructor_validates_organization_and_npx(adapter_factory, mocker):
    with pytest.raises(ValueError, match="cannot be empty"):
        module.AzureDevOpsMCP(organization=" ")
    mocker.patch.object(module.shutil, "which", return_value=None)
    with pytest.raises(RuntimeError, match="npx"):
        adapter_factory()


@pytest.mark.anyio
async def test_list_tools_defaults_to_core(adapter_factory, mocker):
    tools = [make_tool("core_list_projects"), make_tool("search_code")]
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=tools,
    )
    selected = await adapter_factory().list_tools()
    assert [tool.name for tool in selected] == ["core_list_projects"]


@pytest.mark.anyio
@pytest.mark.parametrize(
    "toolsets, expected",
    [
        (["search"], ["search_code"]),
        (["repositories"], ["repo_search_commits", "repo_create_branch"]),
        (["wiki"], ["wiki"]),
        (["work-items"], ["wit_backlog"]),
        (["work"], ["work"]),
        (["test-plans"], ["testplan"]),
        (["pipelines"], ["pipelines_build"]),
        (["advanced-security"], ["advsec_get_alerts"]),
        (["core", "search", "search"], ["core_list_projects", "search_code"]),
        ([], []),
    ],
)
async def test_list_tools_selects_exact_toolsets(
    adapter_factory, mocker, toolsets, expected
):
    tools = [
        make_tool(name)
        for name in (
            "core_list_projects",
            "search_code",
            "repo_search_commits",
            "repo_create_branch",
            "wiki",
            "wit_backlog",
            "work",
            "testplan",
            "pipelines_build",
            "advsec_get_alerts",
            "unclassified_tool",
        )
    ]
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=tools,
    )
    selected = await adapter_factory().list_tools(toolsets=toolsets)
    assert [tool.name for tool in selected] == expected


@pytest.mark.anyio
@pytest.mark.parametrize(
    "toolsets, error",
    [
        (None, TypeError),
        ("search", TypeError),
        (42, TypeError),
        (["unknown"], ValueError),
        (["all"], ValueError),
    ],
)
async def test_invalid_toolsets_fail_before_discovery(
    adapter_factory, mocker, toolsets, error
):
    discover = mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
    )
    with pytest.raises(error):
        await adapter_factory().list_tools(toolsets=toolsets)
    discover.assert_not_awaited()


@pytest.mark.anyio
async def test_all_includes_unclassified_tools(adapter_factory, mocker):
    tools = [make_tool("core_list_projects"), make_tool("unclassified_tool")]
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=tools,
    )
    selected = await adapter_factory().list_tools(toolsets="all")
    assert [tool.name for tool in selected] == [
        "core_list_projects",
        "unclassified_tool",
    ]


@pytest.mark.anyio
async def test_discovery_cache_refresh_and_bypass(adapter_factory, mocker):
    adapter = adapter_factory()
    first, refreshed, bypassed = [
        make_tool(name)
        for name in (
            "core_list_projects",
            "search_code",
            "search_wiki",
        )
    ]
    discover = mocker.patch.object(
        MCPAdapter, "list_tools", new_callable=AsyncMock
    )
    discover.side_effect = [[first], [refreshed], [bypassed]]
    assert (await adapter.list_tools(toolsets="all"))[0].name == first.name
    assert (await adapter.list_tools(toolsets="all"))[0].name == first.name
    assert (await adapter.list_tools(toolsets="all", cache_mode="refresh"))[
        0
    ].name == refreshed.name
    assert (await adapter.list_tools(toolsets="all", cache_mode="bypass"))[
        0
    ].name == bypassed.name
    assert (await adapter.list_tools(toolsets="all"))[0].name == refreshed.name
    assert [
        call.kwargs["cache_mode"] for call in discover.await_args_list
    ] == [
        "use",
        "refresh",
        "bypass",
    ]


@pytest.mark.anyio
async def test_concurrent_selection_discovers_once(adapter_factory, mocker):
    adapter = adapter_factory()

    async def discover(**kwargs):
        await asyncio.sleep(0)
        return [make_tool("core_list_projects")]

    discovery = mocker.patch.object(
        MCPAdapter, "list_tools", side_effect=discover
    )
    await asyncio.gather(
        adapter.list_tools(toolsets="all"),
        adapter.list_tools(toolsets="all", read_only=True),
    )
    discovery.assert_awaited_once()


@pytest.mark.anyio
async def test_read_only_excludes_writes_and_unknown_tools(
    adapter_factory, mocker
):
    tools = [
        make_tool(name)
        for name in (
            "core_list_projects",
            "search_workitem",
            "wit_work_item_attachment",
            "wit_work_item_attachment_upload",
            "wit_work_item_attachment_link",
            "repo_create_branch",
            "wiki_upsert_page",
            "wit_work_item_write",
            "unreviewed_new_tool",
        )
    ]
    adapter = adapter_factory()
    mocker.patch.object(
        MCPAdapter, "list_tools", new_callable=AsyncMock, return_value=tools
    )
    assert [
        tool.name
        for tool in await adapter.list_tools(toolsets="all", read_only=True)
    ] == [
        "core_list_projects",
        "search_workitem",
        "wit_work_item_attachment",
    ]
    assert len(await adapter.list_tools(toolsets="all")) == len(tools)


@pytest.mark.anyio
async def test_action_guard_restricts_schema_and_blocks_direct_coroutine(
    adapter_factory, mocker
):
    original = make_tool("wit_backlog", ["list", "list_work_items", "reorder"])
    adapter = adapter_factory()
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=[original],
    )
    (restricted,) = await adapter.list_tools(toolsets="all", read_only=True)
    assert restricted.args_schema["properties"]["action"]["enum"] == [
        "list",
        "list_work_items",
    ]
    assert "action" in restricted.args_schema["required"]
    assert await restricted.ainvoke({"action": "list"}) == "result"
    original.coroutine.assert_awaited_once_with(action="list")
    for arguments in ({"action": "reorder"}, {}, {"action": []}):
        with pytest.raises(ToolException, match="not permitted"):
            await restricted.coroutine(**arguments)
    with pytest.raises(ToolException, match="not permitted"):
        await restricted.ainvoke({"action": "reorder"})
    assert original.coroutine.await_count == 1
    assert "reorder" in original.args_schema["properties"]["action"]["enum"]


@pytest.mark.anyio
@pytest.mark.parametrize("base_model", [BaseModel, BaseModelV1])
async def test_pydantic_action_schema_is_copied(
    adapter_factory, mocker, base_model
):
    class Arguments(base_model):
        action: str

    original = make_tool("wit_backlog")
    original.args_schema = Arguments
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=[original],
    )
    (restricted,) = await adapter_factory().list_tools(
        toolsets="all", read_only=True
    )
    assert restricted.args_schema["properties"]["action"]["enum"] == [
        "list",
        "list_work_items",
    ]
    assert original.args_schema is Arguments


@pytest.mark.anyio
async def test_unsupported_action_schema_fails_before_execution(
    adapter_factory, mocker
):
    original = make_tool("wit_backlog", ["reorder"])
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=[original],
    )
    with pytest.raises(ValueError, match="no recognized read actions"):
        await adapter_factory().list_tools(toolsets="all", read_only=True)
    original.coroutine.assert_not_awaited()


def search_response():
    nonce = "a" * 32
    metadata = {
        "results": [
            {
                "project": {"name": "project"},
                "repository": {"name": "repo", "id": "repo-id"},
                "path": "/file.py",
                "versions": [{"changeId": "commit"}],
            }
        ]
    }
    return (
        f"<<{nonce}>> untrusted content <<{nonce}>>\n{json.dumps(metadata)}\n"
        + ('{"full_file": "do not include"}\n' + f"<</{nonce}>>")
    )


@pytest.mark.parametrize("format", ["text", "blocks", "dict", "message"])
def test_search_metadata_preserves_boundaries_and_removes_full_file(format):
    response = search_response()
    if format == "blocks":
        response = [{"type": "text", "text": response}]
    elif format == "dict":
        response = {"content": [{"type": "text", "text": response}]}
    elif format == "message":
        response = ToolMessage(content=response, tool_call_id="call")
    trimmed = CodeSearchWrapper.extract_metadata(response)
    assert trimmed.startswith("<<" + "a" * 32 + ">>")
    assert trimmed.endswith("<</" + "a" * 32 + ">>")
    assert '"commit":"commit"' in trimmed
    assert "full_file" not in trimmed


@pytest.mark.anyio
@pytest.mark.parametrize(
    "response_format", ["content", "content_and_artifact"]
)
async def test_search_wrapper_preserves_artifact_and_original_tool(
    response_format,
):
    original = make_tool("search_code", response_format=response_format)
    artifact = {"structured_content": {"full": True}}
    original.coroutine.return_value = (
        (search_response(), artifact)
        if response_format == "content_and_artifact"
        else search_response()
    )
    wrapped = CodeSearchWrapper()(original)
    result = await wrapped.coroutine(searchText="needle")
    content = (
        result[0] if response_format == "content_and_artifact" else result
    )
    assert "full_file" not in content
    if response_format == "content_and_artifact":
        assert result[1] is artifact
    assert wrapped.coroutine is not original.coroutine
    original.coroutine.assert_awaited_once_with(searchText="needle")


@pytest.mark.parametrize(
    "response", [None, "no delimiter", "<<" + "a" * 32 + ">>"]
)
def test_invalid_search_content_fails(response):
    with pytest.raises(ValueError):
        CodeSearchWrapper.extract_metadata(response)


@pytest.mark.anyio
@pytest.mark.parametrize("error", [None, RuntimeError, asyncio.CancelledError])
async def test_real_adapter_reuses_session_and_disconnects(
    adapter_factory, mocker, error
):
    server = FastMCP("test")

    @server.tool()
    async def core_list_projects() -> str:
        return "project"

    # Exercise the actual MCPAdapter and MCP protocol without Azure or npx.
    mocker.patch.object(module, "StdioTransport", return_value=server)
    adapter = adapter_factory()

    async def run():
        async with adapter:
            assert adapter.client.is_connected()
            session = adapter.client.session
            tools = await adapter.list_tools(toolsets="all", read_only=True)
            for _ in range(2):
                result = await tools[0].ainvoke({})
                assert result[0]["text"] == "project"
                assert adapter.client.session is session
            if error is not None:
                raise error()

    if error is None:
        await run()
    else:
        with pytest.raises(error):
            await run()
    assert not adapter.client.is_connected()


@pytest.mark.anyio
async def test_concurrent_toolset_selections_share_real_session(
    adapter_factory, mocker
):
    server = FastMCP("selection-test")

    @server.tool()
    async def core_list_projects() -> str:
        return "project"

    @server.tool()
    async def search_workitem() -> str:
        return "work item"

    mocker.patch.object(module, "StdioTransport", return_value=server)
    adapter = adapter_factory()
    discover = mocker.spy(adapter.client, "list_tools")
    async with adapter:
        session = adapter.client.session
        core_tools, search_tools = await asyncio.gather(
            adapter.list_tools(toolsets=["core"], read_only=True),
            adapter.list_tools(toolsets=["search"], read_only=True),
        )
        assert [tool.name for tool in core_tools] == ["core_list_projects"]
        assert [tool.name for tool in search_tools] == ["search_workitem"]
        results = await asyncio.gather(
            core_tools[0].ainvoke({}),
            search_tools[0].ainvoke({}),
        )
        assert [result[0]["text"] for result in results] == [
            "project",
            "work item",
        ]
        assert adapter.client.session is session
        discover.assert_awaited_once()
    assert not adapter.client.is_connected()


@pytest.mark.anyio
async def test_snapshot_uses_fixed_asof_and_id_cursor_without_200_cap(
    adapter_factory,
    mocker,
):
    query = make_tool("wit_query", actions=["wiql"])
    query.coroutine.side_effect = [
        json.dumps(
            {
                "asOf": "2026-11-18T00:00:00Z",
                "workItems": [{"id": value} for value in range(1, 1001)],
            }
        ),
        json.dumps(
            {
                "workItems": [{"id": 1001}, {"id": 1002}],
            }
        ),
    ]
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=[query],
    )
    result = await adapter_factory().snapshot_work_item_ids(
        "project",
        "project/app",
        target_version="6.1.x",
        iteration_path="project/release",
        config={"tags": ["snapshot"]},
    )
    assert result.complete is True
    assert len(result.work_item_ids) == 1002
    first, second = [call.kwargs for call in query.coroutine.await_args_list]
    assert "[System.Id] > 1000" in second["wiql"]
    assert "ASOF '2026-11-18T00:00:00+00:00'" in second["wiql"]
    assert "ORDER BY [System.Id] ASC" in first["wiql"]
    assert "[System.IterationPath]" in first["wiql"]
    assert "[System.IterationPath] = 'project/release' AND (" in first["wiql"]


@pytest.mark.anyio
@pytest.mark.parametrize("initial_failure", [False, True])
async def test_snapshot_reports_later_retrieval_failure_as_incomplete(
    adapter_factory,
    mocker,
    initial_failure,
):
    query = make_tool("wit_query", actions=["wiql"])
    valid = json.dumps(
        {
            "asOf": "2026-11-18T00:00:00Z",
            "workItems": [{"id": value} for value in range(1, 1001)],
        }
    )
    query.coroutine.side_effect = (
        [ToolException("offline")]
        if initial_failure
        else [valid, ToolException("offline")]
    )
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=[query],
    )
    adapter = adapter_factory()
    if initial_failure:
        with pytest.raises(ToolException):
            await adapter.snapshot_work_item_ids(
                "project",
                "project/app",
                target_version="6.1.x",
            )
    else:
        result = await adapter.snapshot_work_item_ids(
            "project",
            "project/app",
            target_version="6.1.x",
        )
        assert result.complete is False
        assert len(result.work_item_ids) == 1000
        assert result.limitations


@pytest.mark.anyio
@pytest.mark.parametrize(
    "payload",
    [
        {"workItems": []},
        {"asOf": "2026-11-18", "workItems": []},
        {"asOf": "2026-11-18T00:00:00Z", "workItems": [{"id": 2}, {"id": 1}]},
        {"asOf": "2026-11-18T00:00:00Z", "workItems": [{"id": 1}, {"id": 1}]},
    ],
)
async def test_snapshot_rejects_unstable_or_malformed_inventory(
    adapter_factory,
    mocker,
    payload,
):
    query = make_tool("wit_query", actions=["wiql"])
    query.coroutine.return_value = json.dumps(payload)
    mocker.patch.object(
        MCPAdapter,
        "list_tools",
        new_callable=AsyncMock,
        return_value=[query],
    )
    with pytest.raises(ToolException):
        await adapter_factory().snapshot_work_item_ids(
            "project",
            "project/app",
            target_version="6.1.x",
        )
