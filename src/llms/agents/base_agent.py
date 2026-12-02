import asyncio
import atexit
import threading
from abc import ABC, abstractmethod
from collections.abc import Sequence
from contextvars import copy_context
from typing import Any, Generic, TypeVar

InputT = TypeVar("InputT")
OutputT = TypeVar("OutputT")
ContextT = TypeVar("ContextT")
ConfigT = TypeVar("ConfigT")


class BaseAgent(ABC, Generic[InputT, OutputT, ContextT, ConfigT]):
    """Define the shared interface for reusable agents."""

    def __init__(
        self,
        name: str,
        prompt: str,
        model: Any,
        tools: Sequence[Any] | None = None,
    ) -> None:
        """Initialize the agent.

        Args:
            name (str): Agent name.
            prompt (str): System instructions.
            model (Any): Model used by the agent.
            tools (Sequence[Any] | None): Available tools.
        """
        self.name = name
        self.prompt = prompt
        self.tools = list(tools) if tools is not None else []
        self.model = model
        self._sync_runner: asyncio.Runner | None = None
        self._sync_thread: int | None = None

    def run_sync(
        self,
        input: InputT,
        context: ContextT | None = None,
        config: ConfigT | None = None,
    ) -> OutputT:
        """Run the agent on a reusable synchronous event loop.

        Args:
            input (InputT): Input for this invocation.
            context (ContextT | None): Runtime context.
            config (ConfigT | None): Invocation configuration.

        Raises:
            RuntimeError: An event loop is running or another thread owns
                the synchronous runner.

        Returns:
            OutputT: The result of the invocation.
        """
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            pass
        else:
            raise RuntimeError(
                "Use run_async when an event loop is already running"
            )

        if self._sync_runner is None:
            self._sync_runner = asyncio.Runner()
            self._sync_thread = threading.get_ident()
            atexit.register(self._sync_runner.close)
        elif self._sync_thread != threading.get_ident():
            raise RuntimeError(
                "Use a separate agent instance for each sync thread"
            )
        return self._sync_runner.run(
            self.run_async(input, context=context, config=config),
            context=copy_context(),
        )

    @abstractmethod
    async def run_async(
        self,
        input: InputT,
        context: ContextT | None = None,
        config: ConfigT | None = None,
    ) -> OutputT:
        """Run the agent using its existing model and graph.

        Reuse an async agent on the same event loop.

        Args:
            input (InputT): Input for this invocation.
            context (ContextT | None): Runtime context.
            config (ConfigT | None): Invocation configuration.

        Returns:
            OutputT: The result of the invocation.
        """
        raise NotImplementedError

    @staticmethod
    def make_context(*args: Any, **kwargs: Any) -> ContextT | None:
        """Create runtime context for the agent.

        Args:
            *args (Any): Positional context arguments.
            **kwargs (Any): Named context arguments.

        Returns:
            ContextT | None: Runtime context, when required.
        """
        return None
