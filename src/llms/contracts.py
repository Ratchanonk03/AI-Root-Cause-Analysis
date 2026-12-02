from typing import Generic, Literal, Self, TypeVar

from pydantic import BaseModel, ConfigDict, Field, model_validator

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.evidence_type import EvidenceType

TargetT = TypeVar("TargetT")


class EvidenceRequest(BaseModel, Generic[TargetT]):
    target: TargetT = Field(
        description="The target to investigate for evidence."
    )

    objective: str = Field(
        description=(
            "The missing information to obtain and why the selected "
            "inspector can obtain it. Reuse facts already established."
        ),
    )

    preferred_types: list[EvidenceType] = Field(
        description=(
            "Preferred evidence types. Use an empty list when any evidence "
            "type is acceptable. Returned evidence may use other types."
        ),
    )


class InspectorInput(BaseModel):
    """Describe an inspection request and existing evidence."""

    model_config = ConfigDict(extra="forbid")

    evidence_request: EvidenceRequest[str]
    existing_evidence_list: list[EvidenceItem] = Field(default_factory=list)

    @model_validator(mode="after")
    def validate_request(self) -> Self:
        """Reject requests without a target or objective.

        Returns:
            Self: The validated request.
        Raises:
            ValueError: The target or objective is blank.
        """
        request = self.evidence_request
        if not request.target.strip() or not request.objective.strip():
            raise ValueError(
                "The inspection target and objective are required."
            )
        return self


class EvidenceResponse(BaseModel):
    status: Literal["success", "partial", "exhausted"] = Field(
        description="The status of the evidence search."
    )
    new_evidence_list: list[EvidenceItem] = Field(
        default_factory=list,
        description=(
            "Evidence discovered during this run. "
            "Do not repeat evidence already provided."
        ),
    )
    response_message: str | None = Field(
        default=None,
        description=(
            "Directly answer every part of the investigation objective using "
            "the collected evidence. Explain requested behavior, configuration, "
            "and comparisons in plain language. Cite supporting items in "
            "new_evidence_list using [E1], [E2], etc., numbered from 1 in list "
            "order. Explain unresolved limitations. Do not merely report "
            "that inspection finished."
        ),
    )
    limitations: list[str] = Field(
        default_factory=list,
        description=(
            "Limitations that prevented the evidence request from being "
            "answered completely."
        ),
    )


class RootCauseRequest(BaseModel):
    target_testcase: dict = Field(
        description="The test case that to find the root cause of."
    )
    existing_evidence_list: list[EvidenceItem] = Field(
        default_factory=list,
        description=(
            "Evidence that has already been collected. Do not repeat this evidence."
        ),
    )


class RootCauseResponse(BaseModel): ...
