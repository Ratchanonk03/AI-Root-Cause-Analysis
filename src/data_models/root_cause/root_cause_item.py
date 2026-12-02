from typing import Self

from pydantic import BaseModel, Field, model_validator

from data_models.root_cause.root_cause_type import RootCauseType
from data_models.root_cause.inspection_coverage import InspectionCoverage
from data_models.root_cause.reasoning import (
    FactItem,
    LimitationItem,
    ReasonItem,
)
from data_models.evidence.evidence_item import EvidenceItem


class RootCauseItem(BaseModel):
    inspection_coverage: list[InspectionCoverage] = Field(default_factory=list)

    type: RootCauseType = Field(
        description=(
            "The category of the root cause, based on the available evidence."
        ),
        default=RootCauseType.UNKNOWN,
    )

    description: str = Field(
        description=(
            "A specific detailed explanation of the root cause, based on the supporting evidences."
        ),
        default="",
    )

    confidence: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Confidence in the conclusion, between 0.0 and 1.0. "
            "This must reflect the strength of the available evidence."
        ),
        default=0.0,
    )

    reason: str = Field(
        description=(
            "A detailed explanation of how the evidence supports the root cause conclusion."
        ),
        default="",
    )

    facts: list[FactItem] = Field(
        description="Evidence-backed facts used in the final reasoning.",
    )

    reasons: list[ReasonItem] = Field(
        description="Reasons supporting or contradicting the conclusion.",
    )

    limitations: list[LimitationItem] = Field(
        description="Unresolved questions that materially limit the conclusion.",
    )

    evidence_list: list[EvidenceItem] = Field(
        default_factory=list,
        description=("Only the evidence items that directly support this root cause."),
    )

    @model_validator(mode="after")
    def validate_reasoning_references(self) -> Self:
        """Ensure final reasons and facts cite included source material.

        Returns:
            Self: The validated root-cause result.

        Raises:
            ValueError: A fact or reason cites an item omitted from the result.
        """
        fact_ids = {fact.id for fact in self.facts}
        evidence_ids = {evidence.id for evidence in self.evidence_list}

        for fact in self.facts:
            if not set(fact.evidence_ids) <= evidence_ids:
                raise ValueError(f"Fact {fact.id} cites missing evidence")
        for reason in self.reasons:
            if not set(reason.fact_ids) <= fact_ids:
                raise ValueError("A reason cites a missing fact")
        return self
