import asyncio
from contextvars import ContextVar
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from llms.agents.base_agent import BaseAgent


class LoopClient:
    """Enforce the loop ownership required by pooled async HTTP connections."""

    def __init__(self):
        self.loop = None
        self.closed = False

    async def use(self):
        assert not self.closed
        loop = asyncio.get_running_loop()
        if self.loop is None:
            self.loop = loop
        assert self.loop is loop
        return loop

    async def close(self):
        if self.loop is not None:
            assert self.loop is asyncio.get_running_loop()
            assert not self.loop.is_closed()
        self.closed = True


class LifecycleAgent(BaseAgent):
    def __init__(self):
        self.models = []
        super().__init__("test", "", self.make_model())
        self.compiled_graph = object()

    def make_model(self):
        model = SimpleNamespace(
            root_async_client=LoopClient(), root_client=MagicMock()
        )
        self.models.append(model)
        return model

    async def run_async(self, input, context=None, config=None):
        loop = await self.model.root_async_client.use()
        if isinstance(input, ContextVar):
            return input.get()
        if input == "fail":
            raise ValueError("prediction failed")
        if isinstance(input, asyncio.Event):
            input.set()
            await asyncio.Event().wait()
        return loop


def assert_clients_open(agent):
    assert len(agent.models) == 1
    assert not agent.model.root_async_client.closed
    agent.model.root_client.close.assert_not_called()


def test_repeated_sync_calls_reuse_loop_model_and_graph():
    agent = LifecycleAgent()
    model, graph = agent.model, agent.compiled_graph
    try:
        first = agent.run_sync(None)
        assert agent.run_sync(None) is first
        assert agent.model is model
        assert agent.compiled_graph is graph
        assert_clients_open(agent)
    finally:
        agent._sync_runner.close()


def test_sync_failure_allows_next_call():
    agent = LifecycleAgent()
    try:
        with pytest.raises(ValueError, match="prediction failed"):
            agent.run_sync("fail")
        agent.run_sync(None)
        assert_clients_open(agent)
    finally:
        agent._sync_runner.close()


def test_sync_calls_use_current_caller_context():
    agent = LifecycleAgent()
    run_id = ContextVar("run_id", default="unset")
    token = run_id.set("first")
    try:
        assert agent.run_sync(run_id) == "first"
        run_id.set("second")
        assert agent.run_sync(run_id) == "second"
    finally:
        run_id.reset(token)
        agent._sync_runner.close()


@pytest.mark.anyio
async def test_sync_rejects_running_loop_without_allocating_runner():
    agent = LifecycleAgent()
    with pytest.raises(RuntimeError, match="Use run_async"):
        agent.run_sync(None)
    assert agent._sync_runner is None


@pytest.mark.anyio
async def test_concurrent_execution_and_cancellation_preserve_model():
    agent = LifecycleAgent()
    started = asyncio.Event()
    task = asyncio.create_task(agent.run_async(started))
    await started.wait()
    try:
        await agent.run_async(None)
    finally:
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    await agent.run_async(None)
    assert_clients_open(agent)


@pytest.mark.anyio
async def test_async_failure_preserves_model_and_graph():
    agent = LifecycleAgent()
    model, graph = agent.model, agent.compiled_graph
    with pytest.raises(ValueError, match="prediction failed"):
        await agent.run_async("fail")
    await agent.run_async(None)
    assert agent.model is model
    assert agent.compiled_graph is graph
    assert_clients_open(agent)
