"""Inspection requests, responses, and execution outcomes."""

from typing import Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    model_validator,
)

from data_models.root_cause.inspection_coverage import InspectionOutcome
from llms.contracts import EvidenceResponse, InspectorInput
from llms.inspector_capability import InspectorName


class InspectionAttempt(BaseModel):
    """Record an inspector request and its actual outcome."""

    model_config = ConfigDict(
        extra="forbid",
        str_strip_whitespace=True,
    )

    id: str = Field(min_length=1)
    gap_id: str = Field(min_length=1)
    inspector: InspectorName
    outcome: InspectionOutcome
    executed: bool = Field(default=False, strict=True)

    input: InspectorInput
    output: EvidenceResponse | None = None

    error: str | None = Field(default=None, min_length=1)
    recheck_reason: str | None = Field(default=None, min_length=1)
    audit_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_outcome(self) -> Self:
        """Check execution, response, and outcome consistency.

        Returns:
            Self: The validated inspection attempt.

        Raises:
            ValueError: Execution details conflict with the outcome.
        """
        if self.outcome in ("error", "unavailable"):
            if self.output is not None:
                raise ValueError(
                    "Error or unavailable outcomes cannot contain "
                    "an inspector response."
                )
            if self.error is None:
                raise ValueError(
                    "Error or unavailable outcomes require an explanation."
                )
            return self

        if not self.executed:
            raise ValueError(
                "Success, partial, and exhausted outcomes require "
                "an executed inspection."
            )

        if self.output is None:
            raise ValueError(
                "Success, partial, and exhausted outcomes require output."
            )

        if self.outcome != self.output.status:
            raise ValueError(
                "The outcome must match the inspector response status."
            )

        if self.error is not None:
            raise ValueError(
                "An inspector response cannot also contain an execution error."
            )

        return self
