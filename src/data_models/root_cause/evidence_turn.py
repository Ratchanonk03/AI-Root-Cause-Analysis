"""Audit inspector queries and completed evidence turns."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_models.evidence.evidence_type import EvidenceType
from llms.inspector_capability import InspectorName


class InspectorQuery(BaseModel):
    """Record one initial or follow-up inspection query."""

    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)

    inspector: InspectorName
    target: str = Field(min_length=1)
    objective: str = Field(min_length=1)
    preferred_types: list[EvidenceType] = Field(default_factory=list)


class EvidencePlan(BaseModel):
    """Record queries in dispatch order, including same-turn follow-ups."""

    model_config = ConfigDict(extra="forbid")

    gap_id: str = Field(min_length=1)
    queries: list[InspectorQuery]


class EvidenceTurn(BaseModel):
    """Associate a completed investigation turn with its actual attempts."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    gap_id: str = Field(min_length=1)
    plan: EvidencePlan
    inspection_attempt_ids: list[str]

    @model_validator(mode="after")
    def validate_plan(self) -> Self:
        """Check turn ownership and attempt identities.

        Returns:
            Self: The validated turn.
        Raises:
            ValueError: The plan or attempts are inconsistent.
        """
        if self.plan.gap_id != self.gap_id:
            raise ValueError("The evidence plan must target the turn's gap.")
        if len(set(self.inspection_attempt_ids)) != len(
            self.inspection_attempt_ids
        ):
            raise ValueError("Turn attempt IDs must be unique.")
        if len(self.plan.queries) != len(self.inspection_attempt_ids):
            raise ValueError("Each recorded query requires an attempt.")
        return self
