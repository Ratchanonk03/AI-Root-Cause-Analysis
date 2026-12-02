"""Runtime settings shared by investigation nodes."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from config import DEFAULT_EVIDENCE_TURN_BUDGET
from llms.agents.evidence_finder.schemas import EvidenceFinderContext
from llms.inspector_capability import InspectorCapability


class GraphContext(BaseModel):
    """Hold prepared inspection configuration for one investigation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    inspection: EvidenceFinderContext = Field(exclude=True, repr=False)
    evidence_turn_budget: int = Field(
        default=DEFAULT_EVIDENCE_TURN_BUDGET,
        ge=0,
        strict=True,
    )

    @model_validator(mode="after")
    def validate_preparation(self) -> Self:
        """Require prepared inspection configuration.

        Returns:
            Self: The validated graph context.
        Raises:
            ValueError: Inspection configuration is unprepared or changed.
        """
        self.inspection.inspector_capabilities
        return self

    @property
    def inspector_capabilities(self) -> tuple[InspectorCapability, ...]:
        """Return configured inspection access.

        Returns:
            tuple[InspectorCapability, ...]: Prepared capabilities.
        """
        return self.inspection.inspector_capabilities
