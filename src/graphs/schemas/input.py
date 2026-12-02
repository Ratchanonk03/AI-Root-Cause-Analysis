"""Input selectors for a root-cause investigation."""

from typing import Self

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Input(BaseModel):
    """Hold the original report and test-case selectors."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        str_strip_whitespace=True,
    )

    report_name: str | None = Field(default=None, min_length=1)
    report_id: str | None = Field(default=None, min_length=1)
    testcase_name: str | None = Field(default=None, min_length=1)
    testcase_id: str | None = Field(default=None, min_length=1)
    testcase_run_id: str | None = Field(default=None, min_length=1)

    @model_validator(mode="after")
    def validate_selectors(self) -> Self:
        """Require report and test-case selectors.

        Returns:
            Self: The validated input.

        Raises:
            ValueError: Report or test-case selectors are missing.
        """
        if self.report_name is None and self.report_id is None:
            raise ValueError("Provide a report name or report ID.")

        selectors = (
            self.testcase_name,
            self.testcase_id,
            self.testcase_run_id,
        )
        if all(selector is None for selector in selectors):
            raise ValueError("Provide a test-case name, ID, or run ID.")

        return self
