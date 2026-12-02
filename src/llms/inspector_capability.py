"""Shared inspector identities and configured capabilities."""

from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


InspectorName = Literal[
    "report",
    "image",
    "code",
    "azure_dev_ops",
]


class InspectorCapability(BaseModel):
    """Describe an inspector's configured access."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    inspector: InspectorName
    available: bool = Field(strict=True)
    scope: str = Field(min_length=1)
    unavailable_reason: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_availability(self) -> Self:
        """Require an explanation for unavailable access.

        Returns:
            Self: The validated capability.

        Raises:
            ValueError: Unavailable access has no explanation.
        """
        if not self.available and self.unavailable_reason is None:
            raise ValueError(
                "Unavailable inspectors require an explanation."
            )
        return self
