"""Models shared by root-cause investigation and final results."""

from typing import Literal, Self
from uuid import UUID

from pydantic import BaseModel, Field, model_validator

from data_models.root_cause.root_cause_type import RootCauseType


class FactItem(BaseModel):
    """Record a fact directly established by evidence."""

    id: str
    statement: str
    evidence_ids: list[UUID] = Field(min_length=1)


class GapItem(BaseModel):
    """Track a question that could distinguish possible causes."""

    id: str
    question: str
    impact: str = Field(
        min_length=1,
        description=(
            "Explain how possible answers distinguish competing hypotheses "
            "or change the root-cause conclusion."
        ),
    )
    rank: int | None = Field(
        ge=1,
        description=(
            "Priority among open gaps, starting at 1. "
            "Use null for resolved or blocked gaps."
        ),
    )
    status: Literal["open", "resolved", "blocked"]
    resolving_fact_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Existing facts that answer this gap's question. "
            "Required when the gap is resolved."
        ),
    )
    blocked_reason: str | None = None
    related_fact_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Existing facts relevant to investigating this question. "
            "Reuse their supporting evidence instead of requesting "
            "information already established. Related facts do not "
            "necessarily resolve the gap."
        ),
    )
    depends_on_gap_ids: list[str] = Field(
        default_factory=list,
        description=(
            "Gap IDs whose answers are strictly required before this "
            "gap can be investigated. Related questions alone do not "
            "justify a dependency. Waiting on a dependency does not "
            "automatically make this gap blocked."
        ),
    )

    @model_validator(mode="after")
    def validate_dependencies(self) -> Self:
        """Validate this gap's dependency identifiers.

        Returns:
            Self: The validated gap.

        Raises:
            ValueError: A dependency is blank, duplicated, or self-referencing.
        """
        for dependency_id in self.depends_on_gap_ids:
            if not dependency_id.strip():
                raise ValueError(
                    f"Gap {self.id} contains a blank dependency ID."
                )

        if len(self.depends_on_gap_ids) != len(
            set(self.depends_on_gap_ids)
        ):
            raise ValueError(
                f"Gap {self.id} contains duplicate dependency IDs."
            )

        if self.id in self.depends_on_gap_ids:
            raise ValueError(
                f"Gap {self.id} cannot depend on itself."
            )

        return self


class ReasonItem(BaseModel):
    """Explain how facts affect one hypothesis."""

    explanation: str
    fact_ids: list[str] = Field(min_length=1)
    stance: Literal["supports", "contradicts"]


class HypothesisItem(BaseModel):
    """Track a proposed underlying cause."""

    id: str
    claim: str
    root_cause_type: RootCauseType
    reasons: list[ReasonItem] = Field(
        default_factory=list,
        description=(
            "Evidence-backed reasons citing existing facts or valid new facts "
            "in this update. Return an empty list when no facts support the "
            "hypothesis, including initial planning without evidence. "
            "Do not create reasons containing placeholder fact IDs."
        ),
    )
    gap_ids: list[str] = Field(default_factory=list)
    status: Literal["possible", "favored", "rejected"]


class LimitationItem(BaseModel):
    """Explain an unresolved question that limits a final conclusion."""

    gap_id: str
    missing_information: str
    unresolved_reason: str
    impact: str
