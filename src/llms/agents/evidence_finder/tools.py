"""Inspector tools with requests controlled by the investigation agent."""

from typing import Any, Self

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import BaseModel, ConfigDict, Field, model_validator

from llms.contracts import EvidenceRequest
from llms.inspector_capability import InspectorCapability

from .session import InspectionSession


class EvidenceRequestArguments(BaseModel):
    """Describe a request for any configured inspector."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    evidence_request: EvidenceRequest[str]
    recheck_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        """Reject inspection requests without a target or objective.

        Returns:
            Self: The validated tool arguments.

        Raises:
            ValueError: The target or objective is blank.
        """
        if (
            not self.evidence_request.target.strip()
            or not self.evidence_request.objective.strip()
        ):
            raise ValueError(
                "The inspection target and objective are required."
            )
        return self


def make_inspector_tool(
    capability: InspectorCapability,
    session: InspectionSession,
) -> BaseTool:
    """Bind an inspector tool to one invocation's collection and allowance.

    Args:
        capability (InspectorCapability): Inspector purpose and scope.
        session (InspectionSession): Isolated investigation collection.

    Returns:
        BaseTool: An asynchronous tool supporting investigation follow-ups.
    """

    async def inspect(config: RunnableConfig, **kwargs: Any) -> str:
        """Invoke the configured inspector and return its actual findings.

        Args:
            config (RunnableConfig): Tool invocation configuration.
            **kwargs (Any): Validated model-supplied inspection arguments.

        Returns:
            str: Inspector findings or request validation feedback.
        """
        return await session.inspect(capability.inspector, kwargs, config)

    return StructuredTool.from_function(
        coroutine=inspect,
        name=f"inspect_{capability.inspector}",
        description=(
            f"{capability.scope} "
            "Existing evidence and execution scope are supplied by code. "
            "Follow-ups require new evidence and a concrete recheck_reason. "
            "Model calls are shared across this inspector's invocations "
            "within the current evidence turn."
        ),
        args_schema=EvidenceRequestArguments,
    )
