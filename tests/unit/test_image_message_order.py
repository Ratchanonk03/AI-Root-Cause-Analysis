"""Verify image tool batches form valid model conversations."""

import asyncio
import json
from base64 import b64decode
from copy import deepcopy

import pytest
from langchain_core.language_models.fake_chat_models import (
    FakeMessagesListChatModel,
)
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from langchain_openai.chat_models.base import _convert_message_to_dict
from pydantic import Field

from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.message_order import (
    normalize_image_tool_messages,
)
from llms.contracts import EvidenceRequest, InspectorInput


def assistant(*calls: tuple[str, str]) -> AIMessage:
    """Create a batch of named tool calls.

    Args:
        *calls (tuple[str, str]): Tool-call IDs and names.

    Returns:
        AIMessage: Assistant message requesting the tools.
    """
    return AIMessage(
        content="",
        tool_calls=[
            {"id": call_id, "name": name, "args": {}}
            for call_id, name in calls
        ],
    )


def image(call_id: str) -> HumanMessage:
    """Create an image message associated with a tool call.

    Args:
        call_id (str): Originating image tool-call ID.

    Returns:
        HumanMessage: Marked image message.
    """
    return HumanMessage(
        content=[
            {"type": "text", "text": "Verified image source"},
            {"type": "image", "base64": "cGl4ZWxz", "mime_type": "image/png"},
        ],
        additional_kwargs={"image_tool_call_id": call_id},
        id=f"image-{call_id}",
    )


def reply(call_id: str) -> ToolMessage:
    """Create a completed tool reply.

    Args:
        call_id (str): Replied-to tool-call ID.

    Returns:
        ToolMessage: Tool execution result.
    """
    return ToolMessage(content="Completed", tool_call_id=call_id)


def test_mixed_batch_moves_only_generated_image_messages():
    requested = assistant(("load", "load_image"), ("find", "find_images"))
    loaded, pixels, found = reply("load"), image("load"), reply("find")
    user = HumanMessage(content="Inspect the image")
    messages = [user, requested, loaded, pixels, found]
    original = deepcopy(messages)

    ordered = normalize_image_tool_messages(messages)

    assert ordered == [user, requested, loaded, found, pixels]
    assert messages == original
    assert ordered[-1] is pixels
    assert ordered[-1].id == "image-load"
    assert ordered[-1].content == original[3].content
    assert normalize_image_tool_messages(ordered) == ordered


def test_reversed_mixed_batch_is_already_valid():
    messages = [
        assistant(("find", "find_images"), ("load", "load_image")),
        reply("find"),
        reply("load"),
        image("load"),
    ]

    assert normalize_image_tool_messages(messages) == messages


def test_two_image_loads_and_later_batches_preserve_images():
    first, second = image("first"), image("second")
    requested = assistant(
        ("first", "load_image"),
        ("second", "load_image"),
    )
    first_reply, second_reply = reply("first"), reply("second")
    following = [
        HumanMessage(content="Next request"),
        assistant(("third", "load_image")),
        reply("third"),
        image("third"),
    ]
    messages = [
        requested,
        first_reply,
        first,
        second_reply,
        second,
        *following,
    ]

    assert normalize_image_tool_messages(messages) == [
        requested,
        first_reply,
        second_reply,
        first,
        second,
        *following,
    ]


@pytest.mark.parametrize(
    "kind",
    [
        "missing",
        "interrupted",
        "orphan",
        "wrong_id",
        "duplicate_reply",
        "duplicate_call",
        "unmarked_image",
        "wrong_marker",
        "wrong_tool",
    ],
)
def test_invalid_batches_are_not_silently_repaired(kind):
    requested = assistant(("load", "load_image"), ("find", "find_images"))
    cases = {
        "missing": [requested, reply("load"), image("load")],
        "interrupted": [requested, HumanMessage(content="New request")],
        "orphan": [reply("unknown")],
        "wrong_id": [requested, reply("unknown")],
        "duplicate_reply": [requested, reply("load"), reply("load")],
        "duplicate_call": [
            assistant(
                ("same", "load_image"),
                ("same", "find_images"),
            )
        ],
        "unmarked_image": [
            requested,
            reply("load"),
            HumanMessage(content=image("load").content),
            reply("find"),
        ],
        "wrong_marker": [
            requested,
            reply("load"),
            image("unknown"),
            reply("find"),
        ],
        "wrong_tool": [
            requested,
            reply("find"),
            image("find"),
            reply("load"),
        ],
    }

    with pytest.raises(ValueError):
        normalize_image_tool_messages(cases[kind])


class ProtocolCheckingModel(FakeMessagesListChatModel):
    """Reject requests that violate the provider's tool-reply protocol."""

    model_name: str = "gpt-4o"
    observed: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        converted = [_convert_message_to_dict(item) for item in messages]
        for index, message in enumerate(converted):
            calls = message.get("tool_calls") or []
            if not calls:
                continue
            replies = converted[index + 1 : index + 1 + len(calls)]
            assert all(item["role"] == "tool" for item in replies)
            assert {item["tool_call_id"] for item in replies} == {
                item["id"] for item in calls
            }
        self.observed.append(list(messages))
        return super()._generate(messages, stop, run_manager, **kwargs)


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize(
    "scenario",
    [
        "load_then_find",
        "find_then_load",
        "two_loads",
        "failed_load",
        "later_batch",
    ],
)
def test_real_agent_preserves_parallel_tool_protocol(
    tmp_path,
    mocker,
    asynchronous,
    scenario,
):
    for name, pixels in (("first.jpg", b"first"), ("second.jpg", b"second")):
        (tmp_path / name).write_bytes(pixels)

    first = {
        "name": "load_image",
        "args": {"path": "first.jpg"},
        "id": "first",
    }
    second = {
        "name": "load_image",
        "args": {"path": "second.jpg"},
        "id": "second",
    }
    find = {"name": "find_images", "args": {}, "id": "find"}
    batches = {
        "load_then_find": [[first, find]],
        "find_then_load": [[find, first]],
        "two_loads": [[first, second]],
        "failed_load": [
            [
                first,
                {
                    "name": "load_image",
                    "args": {"path": "missing.jpg"},
                    "id": "missing",
                },
            ]
        ],
        "later_batch": [[first], [second, find]],
    }[scenario]
    model = ProtocolCheckingModel(
        responses=[
            *(AIMessage(content="", tool_calls=batch) for batch in batches),
            AIMessage(
                content=json.dumps(
                    {
                        "status": "exhausted",
                        "limitations": ["No locator overlay"],
                    }
                )
            ),
        ]
    )
    mocker.patch(
        "llms.agents.image_inspector.agent.get_base_model",
        return_value=model,
    )
    agent = ImageInspectorAgent()
    context = agent.make_context(
        lookup_path=str(tmp_path),
        report_name="Report",
        test_case_name="Case",
        test_case_id="case",
        test_case_run_id="run",
    )
    request = InspectorInput(
        evidence_request=EvidenceRequest(
            target="Failure screenshot",
            objective="Inspect",
            preferred_types=[],
        )
    )
    if asynchronous:
        result = asyncio.run(agent.run_async(request, context=context))
    else:
        result = agent.run_sync(request, context=context)

    assert result.status == "exhausted"
    assert len(model.observed) == len(batches) + 1
    images = [
        item
        for item in model.observed[-1]
        if isinstance(item, HumanMessage)
        and "image_tool_call_id" in item.additional_kwargs
    ]
    expected = (
        [b"first", b"second"]
        if scenario in {"two_loads", "later_batch"}
        else [b"first"]
    )
    actual = [b64decode(item.content[1]["base64"]) for item in images]
    assert actual == expected
