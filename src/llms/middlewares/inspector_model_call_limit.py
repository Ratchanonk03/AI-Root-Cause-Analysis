"""Bound inspector model calls and reserve the final structured answer."""

from collections.abc import Awaitable, Callable
from contextvars import ContextVar
from threading import Lock

from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain.agents.middleware.model_call_limit import (
    ModelCallLimitExceededError,
)
from langchain.agents.middleware.types import ModelRequest, ModelResponse
from langchain_core.messages import SystemMessage


FINAL_RESPONSE_INSTRUCTION = (
    "This is your final allowed model call. Inspection tools are unavailable. "
    "Return the required structured response using the evidence already "
    "available. Do not invent observations. If the budget prevents a complete "
    "answer, use partial when relevant evidence was collected, or exhausted "
    "when no additional relevant evidence was obtained. Explain unresolved "
    "questions and the model-call budget in limitations."
)


class _InspectorCallBudget:
    """Share one inspector's model allowance across a single evidence turn."""

    def __init__(self, limit: int) -> None:
        """Initialize the counter.

        Args:
            limit (int): Positive model-call allowance.
        Raises:
            ValueError: The allowance is invalid.
        """
        if type(limit) is not int or limit < 1:
            raise ValueError("limit must be a positive integer.")
        self.limit = limit
        self.used = 0
        self._lock = Lock()

    @property
    def remaining(self) -> int:
        """Return unspent calls.

        Returns:
            int: Remaining model-call allowance.
        """
        with self._lock:
            return self.limit - self.used

    def reserve(self) -> None:
        """Count a model call before executing it, including failed calls.

        Raises:
            ValueError: No allowance remains for this inspector.
        """
        with self._lock:
            if self.used >= self.limit:
                raise ValueError("Inspector model-call budget exhausted.")
            self.used += 1


_active_inspector_budget: ContextVar[_InspectorCallBudget | None] = ContextVar(
    "active_inspector_budget", default=None,
)


class _InspectorModelCallLimitMiddleware(ModelCallLimitMiddleware):
    """Limit each inspector invocation and reserve its final response."""

    def __init__(self, max_model_calls: int) -> None:
        """Configure the per-invocation model-call allowance.

        Args:
            max_model_calls (int): Positive allowance including the final
                structured response.

        Raises:
            ValueError: The allowance is not a positive integer.
        """
        if type(max_model_calls) is not int or max_model_calls < 1:
            raise ValueError("max_model_calls must be a positive integer.")

        self._max_model_calls = max_model_calls
        super().__init__(
            run_limit=max_model_calls,
            exit_behavior="error",
        )

    def wrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], ModelResponse],
    ) -> ModelResponse:
        """Apply the allowance to synchronous model execution.

        Args:
            request (ModelRequest): Current model request and agent state.
            handler (Callable): Execute the prepared model request.

        Returns:
            ModelResponse: Model output and any parsed structured response.

        Raises:
            ModelCallLimitExceededError: The final call has no structured
                response.
        """
        budget = _active_inspector_budget.get()
        if budget is not None:
            budget.reserve()
        final_call = self._is_final_call(request)
        prepared = self._prepare_request(request)
        response = handler(prepared)
        return self._check_response(prepared, response, final_call=final_call)

    async def awrap_model_call(
        self,
        request: ModelRequest,
        handler: Callable[[ModelRequest], Awaitable[ModelResponse]],
    ) -> ModelResponse:
        """Apply the allowance to asynchronous model execution.

        Args:
            request (ModelRequest): Current model request and agent state.
            handler (Callable): Execute the prepared model request.

        Returns:
            ModelResponse: Model output and any parsed structured response.

        Raises:
            ModelCallLimitExceededError: The final call has no structured
                response.
        """
        budget = _active_inspector_budget.get()
        if budget is not None:
            budget.reserve()
        final_call = self._is_final_call(request)
        prepared = self._prepare_request(request)
        response = await handler(prepared)
        return self._check_response(prepared, response, final_call=final_call)

    def _is_final_call(self, request: ModelRequest) -> bool:
        """Identify the last permitted model call.

        Args:
            request (ModelRequest): Request containing invocation counters.

        Returns:
            bool: Whether this call must produce the final response.
        """
        completed = request.state.get("run_model_call_count", 0)
        budget = _active_inspector_budget.get()
        return (
            completed >= self._max_model_calls - 1
            or (budget is not None and budget.remaining == 0)
        )

    def _prepare_request(self, request: ModelRequest) -> ModelRequest:
        """Reserve the final call for structured output.

        Args:
            request (ModelRequest): Original request.

        Returns:
            ModelRequest: Original request or a finalization request.
        """
        if not self._is_final_call(request):
            return request

        system_message = request.system_message
        if system_message is None:
            system_message = SystemMessage(
                content=FINAL_RESPONSE_INSTRUCTION
            )
        else:
            content = system_message.content
            if isinstance(content, str):
                content = f"{content}\n\n{FINAL_RESPONSE_INSTRUCTION}"
            else:
                content = [
                    *content,
                    {"type": "text", "text": FINAL_RESPONSE_INSTRUCTION},
                ]
            system_message = system_message.model_copy(
                update={"content": content}
            )

        return request.override(
            tools=[],
            tool_choice=None,
            system_message=system_message,
        )

    def _check_response(
        self,
        request: ModelRequest,
        response: ModelResponse,
        *,
        final_call: bool | None = None,
    ) -> ModelResponse:
        """Reject an unfinished final response without another model call.

        Args:
            request (ModelRequest): Executed request.
            response (ModelResponse): Returned model output.
            final_call (bool | None, optional): Whether the call was final
                when reserved. Defaults to None.

        Returns:
            ModelResponse: Accepted model output.

        Raises:
            ModelCallLimitExceededError: Final structured output is missing.
        """
        if final_call is None:
            final_call = self._is_final_call(request)
        if final_call and response.structured_response is None:
            raise ModelCallLimitExceededError(
                thread_count=(
                    request.state.get("thread_model_call_count", 0) + 1
                ),
                run_count=self._max_model_calls,
                thread_limit=None,
                run_limit=self._max_model_calls,
            )
        return response
