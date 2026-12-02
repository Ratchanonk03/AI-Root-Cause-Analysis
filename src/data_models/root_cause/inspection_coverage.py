"""Describe actual source coverage separately from search results."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from llms.inspector_capability import InspectorName


InspectionOutcome = Literal[
    "success", "partial", "exhausted", "unavailable", "error",
]


class InspectionCoverage(BaseModel):
    """Record source coverage independently of the root-cause conclusion."""

    model_config = ConfigDict(extra="forbid")

    inspector: InspectorName
    status: Literal["not_inspected", "completed", "failed", "unavailable"]
    executed_count: int = Field(ge=0, strict=True)
    last_outcome: InspectionOutcome | None = None
    explanation: str
