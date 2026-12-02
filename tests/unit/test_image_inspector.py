import asyncio
import json
from base64 import b64decode
from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from langchain.messages import AIMessage
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_openai.chat_models.base import _convert_message_to_dict
from pydantic import ValidationError

from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.schemas import (
    ImageInspectorContext,
    ReportImageReference,
)
from llms.agents.image_inspector.tools.load_image import load_image
from llms.contracts import EvidenceRequest, EvidenceResponse, InspectorInput
from llms.middlewares import ToolOutputMaxMiddleware


@pytest.fixture
def inspector(mocker):
    mocker.patch(
        "llms.agents.image_inspector.agent.get_base_model"
    ).return_value.model_name = "gpt-4o"
    mocker.patch("llms.agents.image_inspector.agent.create_agent")
    return ImageInspectorAgent()


@pytest.fixture
def context(tmp_path):
    return ImageInspectorAgent.make_context(
        lookup_path=str(tmp_path),
        report_name="report",
        test_case_name="case-name",
        test_case_id="case-id",
        test_case_run_id="run-id",
    )


@pytest.fixture
def inspection_input():
    return InspectorInput(
        evidence_request=EvidenceRequest[str](
            target="image.png",
            objective="Read the error",
            preferred_types=[],
        )
    )


def test_sync_prepares_lookup_context_without_opening_image(
    inspector, inspection_input, context
):
    inspector.compiled_graph.invoke.return_value = {
        "structured_response": {"status": "exhausted"}
    }
    config = {"tags": ["inspection"]}
    assert (
        inspector.run_sync(inspection_input, context, config).status
        == "exhausted"
    )
    args, kwargs = inspector.compiled_graph.invoke.call_args
    request = json.loads(args[0]["messages"][0].content)
    assert request["evidence_request"]["target"] == "image.png"
    assert request["lookup_path"] == context.lookup_path
    assert request["report_name"] == "report"
    assert request["target_testcase"] == {
        "name": "case-name",
        "id": "case-id",
        "run_id": "run-id",
    }
    assert "source" not in request
    assert kwargs == {"context": context, "config": config}


@pytest.mark.anyio
async def test_async_forwards_context(inspector, inspection_input, context):
    response = EvidenceResponse(
        status="exhausted", limitations=["Image not found"]
    )
    inspector.compiled_graph.ainvoke = AsyncMock(
        return_value={"structured_response": response}
    )
    assert await inspector.run_async(inspection_input, context) is response
    assert (
        inspector.compiled_graph.ainvoke.call_args.kwargs["context"] is context
    )


def test_context_is_required(inspector, inspection_input):
    with pytest.raises(ValueError, match="Context is required"):
        inspector.run_sync(inspection_input)
    inspector.compiled_graph.invoke.assert_not_called()


@pytest.mark.anyio
async def test_context_is_required_async(inspector, inspection_input):
    with pytest.raises(ValueError, match="Context is required"):
        await inspector.run_async(inspection_input)


def test_all_context_fields_are_required():
    assert all(
        field.is_required()
        for name, field in ImageInspectorContext.model_fields.items()
        if name != "image_references"
    )
    assert not ImageInspectorContext.model_fields[
        "image_references"
    ].is_required()
    with pytest.raises(ValidationError):
        ImageInspectorContext(lookup_path="reports")


def test_missing_structured_response(inspector, inspection_input, context):
    inspector.compiled_graph.invoke.return_value = {}
    with pytest.raises(ValueError, match="structured response"):
        inspector.run_sync(inspection_input, context)


def test_image_tools_and_middleware_requirements(inspector):
    assert {tool.name for tool in inspector.tools} == {
        "find_images",
        "load_image",
    }
    for middleware in inspector.middlewares:
        if callable(getattr(middleware, "as_prompt", None)):
            assert middleware.as_prompt() in inspector.prompt
    output_limit = next(
        item
        for item in inspector.middlewares
        if isinstance(item, ToolOutputMaxMiddleware)
    )
    assert output_limit.exception_mode == "return"
    assert output_limit.max_tokens == 30_000
    assert (
        "runtime"
        not in load_image.tool_call_schema.model_json_schema()["properties"]
    )


@pytest.mark.parametrize("absolute", [False, True])
def test_load_image_returns_pixels_and_verified_source(
    tmp_path, context, absolute
):
    path = tmp_path / "nested" / "image.PNG"
    path.parent.mkdir()
    path.write_bytes(b"image bytes")
    reference = str(path) if absolute else "nested/image.PNG"
    result = load_image.func(
        reference, SimpleNamespace(context=context, tool_call_id="load")
    )
    tool_message, image_message = result.update["messages"]
    assert tool_message.status == "success"
    assert tool_message.tool_call_id == "load"
    assert json.loads(tool_message.content)["source"] == {
        "source_type": "file",
        "file_path": str(path.resolve()),
        "is_available": True,
    }
    assert image_message.content[1]["mime_type"] == "image/png"
    assert image_message.additional_kwargs["image_tool_call_id"] == "load"
    assert b64decode(image_message.content[1]["base64"]) == b"image bytes"
    assert isinstance(_convert_message_to_dict(tool_message)["content"], str)
    converted = _convert_message_to_dict(image_message)
    assert converted["role"] == "user"
    assert converted["content"][1]["type"] == "image_url"
    assert converted["content"][1]["image_url"]["url"].startswith(
        "data:image/png;base64,"
    )


@pytest.mark.parametrize(
    "reference", ["missing.png", "unsupported.gif", "directory.png"]
)
def test_load_image_returns_recoverable_error(tmp_path, context, reference):
    if reference == "directory.png":
        (tmp_path / reference).mkdir()
    result = load_image.func(
        reference, SimpleNamespace(context=context, tool_call_id="load")
    )
    assert result.status == "error"
    assert result.tool_call_id == "load"
    assert isinstance(result.content, str)
    assert "Could not load image" in result.content
    assert "is_available" not in result.content


def test_image_discovery_then_load_image(inspector, tmp_path, context):
    image = tmp_path / "report" / "image.png"
    image.parent.mkdir()
    image.write_bytes(b"pixels")
    search = next(
        tool for tool in inspector.tools if tool.name == "find_images"
    )
    discovered = search.func(SimpleNamespace(context=context))
    relative = discovered["images"][0]["file_path"]
    result = load_image.func(
        relative, SimpleNamespace(context=context, tool_call_id="load")
    )
    tool_message = result.update["messages"][0]
    assert tool_message.status == "success"
    assert json.loads(tool_message.content)["source"]["file_path"] == str(
        image.resolve()
    )


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("discovery", [False, True])
def test_real_graph_searches_loads_and_returns_response(
    tmp_path,
    context,
    mocker,
    asynchronous,
    discovery,
):
    class ToolCallingModel(FakeMessagesListChatModel):
        model_name: str = "gpt-4o"

        def bind_tools(self, tools, **kwargs):
            return self

        def _generate(self, messages, stop=None, run_manager=None, **kwargs):
            if self.i == 0:
                request = json.loads(messages[1].content)
                assert request["image_references"][0]["file_path"] == (
                    "nested/failure.jpg"
                )
            if self.i == (2 if discovery else 1):
                image_messages = [
                    message
                    for message in messages
                    if message.type == "human"
                    and isinstance(message.content, list)
                ]
                assert image_messages
                assert (
                    b64decode(image_messages[-1].content[1]["base64"])
                    == b"image bytes"
                )
                loaded = next(
                    message
                    for message in messages
                    if getattr(message, "tool_call_id", None) == "load"
                )
                assert loaded.status == "success"
            return super()._generate(
                messages, stop=stop, run_manager=run_manager, **kwargs
            )

    image = tmp_path / "nested" / "failure.jpg"
    image.parent.mkdir()
    image.write_bytes(b"image bytes")
    context = context.model_copy(
        update={
            "image_references": [
                ReportImageReference(
                    file_path="nested/failure.jpg",
                    module_run_id="module-1",
                    module_name="Failed module",
                    log_index=13,
                    log_level="FAILURE",
                )
            ],
        }
    )
    discovery_responses = (
        [
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "find_images",
                        "args": {},
                        "id": "search",
                    }
                ],
            )
        ]
        if discovery
        else []
    )
    model = ToolCallingModel(
        responses=[
            *discovery_responses,
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "load_image",
                        "args": {"path": "nested/failure.jpg"},
                        "id": "load",
                    }
                ],
            ),
            AIMessage(
                content=json.dumps(
                    {
                        "status": "exhausted",
                        "limitations": ["No relevant observation"],
                    }
                )
            ),
        ]
    )
    mocker.patch(
        "llms.agents.image_inspector.agent.get_base_model", return_value=model
    )
    agent = ImageInspectorAgent()
    input = InspectorInput(
        evidence_request=EvidenceRequest[str](
            target="image.png",
            objective="Read error",
            preferred_types=[],
        )
    )
    if asynchronous:
        result = asyncio.run(
            agent.run_async(
                input, context=context, config={"recursion_limit": 32}
            )
        )
    else:
        result = agent.run_sync(
            input, context=context, config={"recursion_limit": 32}
        )
    assert result.status == "exhausted"
    assert result.limitations == ["No relevant observation"]
