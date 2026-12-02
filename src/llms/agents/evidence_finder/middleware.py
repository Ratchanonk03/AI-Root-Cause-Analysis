"""Stop an investigation when its inspection allowance is exhausted."""

from typing import Any

from langchain.agents import AgentState
from langchain.agents.middleware import AgentMiddleware, hook_config
from langchain_core.messages import AIMessage
from langgraph.runtime import Runtime

from .schemas import EvidenceFinderContext
from .session import InspectionSession


class InvestigationControlMiddleware(AgentMiddleware):
    """End the local conversation after its reserved allowance is used."""

    def __init__(self, session: InspectionSession) -> None:
        """Bind controls to one investigation session.

        Args:
            session (InspectionSession): Invocation-local allowance tracking.
        """
        self._session = session

    @hook_config(can_jump_to=["end"])
    def before_model(
        self,
        state: AgentState,
        runtime: Runtime[EvidenceFinderContext],
    ) -> dict[str, Any] | None:
        """Stop before another model call when inspector budgets are spent.

        Args:
            state (AgentState): Private conversation state.
            runtime (Runtime[EvidenceFinderContext]): Execution context.

        Returns:
            dict[str, Any] | None: End routing, or None to continue.
        """
        if self._session.has_allowance:
            return None
        return {
            "jump_to": "end",
            "messages": [AIMessage(content="Inspection allowance exhausted.")],
        }

    @hook_config(can_jump_to=["end"])
    async def abefore_model(
        self,
        state: AgentState,
        runtime: Runtime[EvidenceFinderContext],
    ) -> dict[str, Any] | None:
        """Apply the same allowance check to asynchronous execution.

        Args:
            state (AgentState): Private conversation state.
            runtime (Runtime[EvidenceFinderContext]): Execution context.

        Returns:
            dict[str, Any] | None: End routing, or None to continue.
        """
        return self.before_model(state, runtime)
