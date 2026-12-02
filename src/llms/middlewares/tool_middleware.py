import inspect
import json
from functools import wraps
from typing import Any, Callable, Awaitable, Literal

import tiktoken
from jsonschema.validators import validator_for

from langchain.agents.middleware import AgentMiddleware, AgentState
from langchain.tools.tool_node import ToolCallRequest
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, ToolCall, ToolMessage
from langchain_core.runnables import RunnableLambda
from langchain_core.utils.pydantic import model_json_schema
from langgraph.types import Command
from langgraph.runtime import Runtime

comparable = int | float


def runnable_lambda(func: Callable) -> Callable:
    """Run a sync or async tool middleware hook with named LangChain callbacks."""

    if inspect.iscoroutinefunction(func):

        @wraps(func)
        async def async_wrapped(
            self: AgentMiddleware,
            request: ToolCallRequest,
            handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
        ) -> ToolMessage | Command:
            async def execute(tool_call: ToolCall) -> ToolMessage | Command:
                return await func(self, request, handler)

            return await RunnableLambda(
                execute,
                name=f"{self.name}.{func.__name__}",
            ).ainvoke(
                request.tool_call,
                config=request.runtime.config if request.runtime is not None else None,
            )

        return async_wrapped

    @wraps(func)
    def sync_wrapped(
        self: AgentMiddleware,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        def execute(tool_call: ToolCall) -> ToolMessage | Command:
            return func(self, request, handler)

        return RunnableLambda(
            execute,
            name=f"{self.name}.{func.__name__}",
        ).invoke(
            request.tool_call,
            config=request.runtime.config if request.runtime is not None else None,
        )

    return sync_wrapped


class ToolArgsValidateMiddleware(AgentMiddleware):
    """Validate model-supplied arguments against the called tool's schema.

    Invalid arguments return an error ToolMessage without executing the tool.
    Arguments are never coerced or modified. Ordinary object schemas reject
    undeclared top-level arguments unless they specify an extra-property policy.
    Composed schemas retain their declared behavior. Invalid schemas raise
    configuration errors. JSON Schema format annotations are not enforced.
    """

    def as_prompt(self) -> str:
        return (
            "Tool arguments must match the called tool's schema. "
            "If validation fails, correct the reported arguments before retrying."
        )

    @runnable_lambda
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        if error is not None:
            return error
        return handler(request)

    @runnable_lambda
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        if error is not None:
            return error
        return await handler(request)

    def _validate_request(self, request: ToolCallRequest) -> ToolMessage | None:
        tool = request.tool
        if tool is None:
            return None

        tool_schema = tool.tool_call_schema
        schema = (
            dict(tool_schema)
            if isinstance(tool_schema, dict)
            else model_json_schema(tool_schema)
        )

        # Do not change property evaluation for composed or referenced schemas.
        composition_keywords = {
            "$ref",
            "allOf",
            "anyOf",
            "oneOf",
            "if",
            "then",
            "else",
            "dependentSchemas",
            "unevaluatedProperties",
        }
        if (
            "properties" in schema
            and "additionalProperties" not in schema
            and "patternProperties" not in schema
            and not composition_keywords.intersection(schema)
        ):
            schema["additionalProperties"] = False

        validator_class = validator_for(schema)
        validator_class.check_schema(schema)
        validator = validator_class(schema)
        errors = sorted(
            validator.iter_errors(request.tool_call["args"]),
            key=lambda error: (
                tuple(str(part) for part in error.absolute_path),
                error.message,
            ),
        )
        if not errors:
            return None

        details = []
        for error in errors:
            path = "arguments"
            for part in error.absolute_path:
                if isinstance(part, int):
                    path += f"[{part}]"
                else:
                    path += f"[{part!r}]"
            details.append(f"- {path}: {error.message}")

        return ToolMessage(
            content=(
                f"Invalid arguments for tool '{tool.name}':\n"
                + "\n".join(details)
                + "\nThe tool was not executed. "
                "Correct the arguments to match the tool schema and retry."
            ),
            tool_call_id=request.tool_call["id"],
            name=tool.name,
            status="error",
        )


class ToolArgsNotIdenticalMiddleware(AgentMiddleware):
    """Block successful duplicates and bound identical failed calls per user turn.

    Counts are derived from ToolMessage statuses in history. Identical calls in
    one AI message are restricted to its first occurrence. Blocked calls do not
    consume the failure budget. Unexpected tool exceptions still propagate.
    """

    def __init__(self, *, failed_limit: int = 3) -> None:
        super().__init__()
        if (
            isinstance(failed_limit, bool)
            or not isinstance(failed_limit, int)
            or failed_limit < 1
        ):
            raise ValueError("failed_limit must be a positive integer")
        self.failed_limit = failed_limit

    def as_prompt(self) -> str:
        return (
            "# Identical Args Guideline\n\n"
            "These rules apply to calls with the same tool name and identical "
            "arguments during the current user turn.\n\n"
            "- Never repeat a call that already succeeded. Reuse its result.\n"
            f"- At most {self.failed_limit} failed attempts are allowed "
            "for each identical call.\n"
            "- Failed responses report progress as used/allowed.\n"
            "- Correct invalid arguments before retrying.\n"
            "- After the failure budget is exhausted, use a materially different "
            "request or return the evidence gathered with a structured limitation.\n"
            "- Do not submit identical calls together in one model response."
        )

    @runnable_lambda
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        return error if error is not None else handler(request)

    @runnable_lambda
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        return error if error is not None else await handler(request)

    @staticmethod
    def _turn_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
        for index in range(len(messages) - 1, -1, -1):
            if isinstance(messages[index], HumanMessage):
                return messages[index + 1:]
        return messages

    def _outcomes(self, messages: list[BaseMessage]) -> tuple[set[str], dict[str, int]]:
        calls = {}
        results = {}
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    calls[call["id"]] = self._tool_call_signature(call["name"], call["args"])
            elif isinstance(message, ToolMessage):
                results[message.tool_call_id] = message
        succeeded = set()
        failures = {}
        for call_id, result in results.items():
            signature = calls.get(call_id)
            if signature is None or result.additional_kwargs.get("duplicate_call_blocked"):
                continue
            if result.status == "success":
                succeeded.add(signature)
            elif result.status == "error":
                failures[signature] = failures.get(signature, 0) + 1
        return succeeded, failures

    def _rejection(
        self, call: ToolCall, messages: list[BaseMessage]
    ) -> ToolMessage | None:
        messages = self._turn_messages(messages)
        current_index = len(messages)
        earlier_calls = []
        for index, message in enumerate(messages):
            if not isinstance(message, AIMessage):
                continue
            for position, candidate in enumerate(message.tool_calls):
                if candidate["id"] == call["id"]:
                    current_index = index
                    earlier_calls = message.tool_calls[:position]
                    break
            else:
                continue
            break
        succeeded, failures = self._outcomes(messages[:current_index])
        signature = self._tool_call_signature(call["name"], call["args"])
        count = failures.get(signature, 0)
        if signature in succeeded:
            reason = "This tool already succeeded with identical arguments. Reuse its result."
        elif count >= self.failed_limit:
            reason = (
                f"Failed attempts for identical call: {count}/{self.failed_limit} allowed. "
                "Failure budget exhausted. Use a materially different request or return "
                "the evidence gathered with a structured limitation."
            )
        elif any(
            self._tool_call_signature(c["name"], c["args"]) == signature
            for c in earlier_calls
        ):
            reason = "An identical call appears earlier in this model response. Wait for its result."
        else:
            return None
        return ToolMessage(
            content="Blocked duplicate tool call: " + reason,
            tool_call_id=call["id"],
            name=call["name"],
            status="error",
            additional_kwargs={"duplicate_call_blocked": True},
        )

    def _validate_request(self, request: ToolCallRequest) -> ToolMessage | None:
        return self._rejection(request.tool_call, request.state.get("messages", []))

    def after_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        # Block before tool middleware runs, including outer argument validators.
        messages = state.get("messages", [])
        if not messages or not isinstance(messages[-1], AIMessage):
            return None
        blocked = [
            error for call in messages[-1].tool_calls
            if (error := self._rejection(call, messages)) is not None
        ]
        return {"messages": blocked} if blocked else None

    async def aafter_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return self.after_model(state, runtime)

    def before_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        messages = self._turn_messages(state.get("messages", []))
        calls = {}
        seen = set()
        counts = {}
        updates = []
        for message in messages:
            if isinstance(message, AIMessage):
                for call in message.tool_calls:
                    calls[call["id"]] = self._tool_call_signature(call["name"], call["args"])
                continue
            if not isinstance(message, ToolMessage) or message.status != "error":
                continue
            signature = calls.get(message.tool_call_id)
            if (
                signature is None
                or message.tool_call_id in seen
                or message.additional_kwargs.get("duplicate_call_blocked")
            ):
                continue
            seen.add(message.tool_call_id)
            counts[signature] = counts.get(signature, 0) + 1
            if message.additional_kwargs.get("identical_call_failure_notice"):
                continue
            notice = (
                f"Failed attempts for identical call: "
                f"{counts[signature]}/{self.failed_limit} allowed."
            )
            if counts[signature] >= self.failed_limit:
                notice += " Failure budget exhausted. Further identical calls will be blocked."
            content = (
                message.content + "\n\n" + notice
                if isinstance(message.content, str)
                else [*message.content, {"type": "text", "text": notice}]
            )
            updates.append(message.model_copy(update={
                "content": content,
                "additional_kwargs": {
                    **message.additional_kwargs,
                    "identical_call_failure_notice": True,
                },
            }))
        return {"messages": updates} if updates else None

    async def abefore_model(self, state: AgentState, runtime: Runtime) -> dict[str, Any] | None:
        return self.before_model(state, runtime)

    @staticmethod
    def _tool_call_signature(tool_name: str, args: dict) -> str:
        return json.dumps(
            {"name": tool_name, "args": args},
            sort_keys=True,
            separators=(",", ":"),
        )


class ToolArgsMaxMiddleware(AgentMiddleware):
    """Enforce maximum values for named numeric tool-call arguments.

    Missing arguments are ignored. Incomparable or excessive values return
    an error ToolMessage without executing the tool.

    Args:
        **kwargs: Tool-call argument names mapped to maximum allowed values.

    Raises:
        ValueError: If a configured maximum is not an int or float.

    Example:
        ToolArgsMaxMiddleware(max_items=10, max_length=100)
        enforces max_items <= 10 and max_length <= 100 when present.
    """

    def __init__(self, **kwargs: int | float) -> None:
        self.validate_kwargs(kwargs)
        self.kwargs = kwargs

    def validate_kwargs(self, kwargs: dict) -> None:
        """Validate the types of configured maximum values.

        Args:
            kwargs: Tool-call argument names mapped to maximum allowed values.

        Raises:
            ValueError: If a configured maximum is not an int or float.
        """
        for key, maximum in kwargs.items():
            if key not in kwargs:
                continue

            if not isinstance(maximum, comparable):
                raise ValueError(
                    f"Maximum value for {key} must be a number or float, got {type(maximum)}"
                )

    @runnable_lambda
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        if error is not None:
            return error
        return handler(request)

    @runnable_lambda
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        if error is not None:
            return error
        return await handler(request)

    def _validate_request(self, request: ToolCallRequest) -> ToolMessage | None:
        args = request.tool_call["args"]

        for key, maximum in self.kwargs.items():
            if key not in args:
                continue

            value = args[key]

            try:
                exceed = value > maximum
            except TypeError:
                return ToolMessage(
                    content=(
                        f"Cannot compare {key}={value!r} (type: {type(value)}) with maximum={maximum!r} (type: {type(maximum)}). "
                        f"Retry with a numeric value."
                    ),
                    tool_call_id=request.tool_call["id"],
                    name=request.tool_call["name"],
                    status="error",
                )

            if exceed:
                return ToolMessage(
                    content=(
                        f"{key}={value} exceeds the maximum of {maximum}. "
                        f"Retry with {key} <= {maximum}."
                    ),
                    tool_call_id=request.tool_call["id"],
                    name=request.tool_call["name"],
                    status="error",
                )

        return None

    def as_prompt(self) -> str:
        """Return maximum constraints for inclusion in an agent prompt.

        The caller must add this text to the prompt; it is not added automatically.
        """

        prompt = "Tool call arguments maximum constraints:\n"

        return prompt + "\n".join(
            f"- {key} must be less than or equal to {value}"
            for key, value in self.kwargs.items()
        )


class ToolArgsMinMiddleware(AgentMiddleware):
    """Enforce minimum values for named numeric tool-call arguments.

    Missing arguments are ignored. Incomparable values or values below
    the minimum return an error ToolMessage without executing the tool.

    Args:
        **kwargs: Tool-call argument names mapped to minimum allowed values.

    Raises:
        ValueError: If a configured minimum is not an int or float.

    Example:
        ToolArgsMinMiddleware(min_items=1, min_length=10)
        enforces min_items >= 1 and min_length >= 10 when present.
    """

    def __init__(self, **kwargs: int | float) -> None:
        self.validate_kwargs(kwargs)
        self.kwargs = kwargs

    def validate_kwargs(self, kwargs: dict) -> None:
        """Validate the types of configured minimum values.

        Args:
            kwargs: Tool-call argument names mapped to minimum allowed values.

        Raises:
            ValueError: If a configured minimum is not an int or float.
        """
        for key, minimum in kwargs.items():
            if key not in kwargs:
                continue

            if not isinstance(minimum, comparable):
                raise ValueError(
                    f"Minimum value for {key} must be a number or float, got {type(minimum)}"
                )

    @runnable_lambda
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        if error is not None:
            return error
        return handler(request)

    @runnable_lambda
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        error = self._validate_request(request)
        if error is not None:
            return error
        return await handler(request)

    def _validate_request(self, request: ToolCallRequest) -> ToolMessage | None:
        args = request.tool_call["args"]

        for key, minimum in self.kwargs.items():
            if key not in args:
                continue

            value = args[key]

            try:
                below = value < minimum
            except TypeError:
                return ToolMessage(
                    content=(
                        f"Cannot compare {key}={value!r} (type: {type(value)}) with minimum={minimum!r} (type: {type(minimum)}). "
                        f"Retry with a numeric value."
                    ),
                    tool_call_id=request.tool_call["id"],
                    name=request.tool_call["name"],
                    status="error",
                )

            if below:
                return ToolMessage(
                    content=(
                        f"{key}={value} is below the minimum of {minimum}. "
                        f"Retry with {key} >= {minimum}."
                    ),
                    tool_call_id=request.tool_call["id"],
                    name=request.tool_call["name"],
                    status="error",
                )

        return None

    def as_prompt(self) -> str:
        """Return a string representation of the middleware's constraints."""

        prompt = "Tool call arguments minimum constraints:\n"
        return prompt + "\n".join(
            f"- {key} must be greater than or equal to {value}"
            for key, value in self.kwargs.items()
        )


class ToolOutputMaxMiddleware(AgentMiddleware):
    """Reject ToolMessage text that exceeds a token limit after tool execution.

    Count string content and text blocks only; ignore metadata and non-text
    blocks. Command results pass through without validation. Output is not
    truncated.

    Args:
        model: Model name used to select the tiktoken encoding.
        max_tokens: Maximum text tokens per tool response. Defaults to 30000.
        exception_mode: Handling of output extraction and validation errors. Defaults to "raise".

    Raises:
        KeyError: During initialization if tiktoken cannot map the model name to an encoding.
        ValueError: During output validation if text exceeds max_tokens and exception_mode is "raise".
    """

    def __init__(
        self,
        model: str,
        max_tokens: int = 30000,
        exception_mode: Literal["raise", "return"] = "raise",
    ) -> None:
        self.max_tokens = max_tokens
        self.model = model
        self.exception_mode = exception_mode
        self.encoder = tiktoken.encoding_for_model(model)

    @runnable_lambda
    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command],
    ) -> ToolMessage | Command:
        response = handler(request)
        return self._validate_response(request, response)

    @runnable_lambda
    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command]],
    ) -> ToolMessage | Command:
        response = await handler(request)
        return self._validate_response(request, response)

    def _validate_response(
        self,
        request: ToolCallRequest,
        response: ToolMessage | Command,
    ) -> ToolMessage | Command:
        if not isinstance(response, ToolMessage):
            return response

        try:
            tool_output = self._get_tool_message_content(response)
            if tool_output is None:
                return response

            token_count = len(self.encoder.encode(tool_output, disallowed_special=()))
            if token_count > self.max_tokens:
                raise ValueError(
                    f"Tool output exceeds maximum token limit of {self.max_tokens}. "
                    f"Current token count: {token_count}. "
                    "Try to reduce the output size"
                )

        except Exception as e:
            if self.exception_mode == "raise":
                raise
            else:
                return ToolMessage(
                    content=(f"Error in ToolOutputMaxMiddleware: {str(e)}. "),
                    tool_call_id=request.tool_call["id"],
                    name=request.tool_call["name"],
                    status="error",
                )

        return response

    def as_prompt(self) -> str:
        """Return a string representation of the middleware's constraints."""
        return f"Tool output maximum constraint:\n- Output must be less than or equal to {self.max_tokens} tokens"

    def _get_tool_message_content(self, message: ToolMessage) -> str | None:
        """Join tool text with newlines, excluding metadata and non-text blocks.

        Return string content unchanged, or None if a block list has no text.
        """
        content = message.content

        if isinstance(content, str):
            return content

        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif block.get("type") == "text":
                text = block.get("text")
                if isinstance(text, str):
                    parts.append(text)

        return "\n".join(parts) if parts else None
