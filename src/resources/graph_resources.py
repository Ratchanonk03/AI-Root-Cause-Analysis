"""Resources resolved for a graph investigation."""

from pydantic import BaseModel, ConfigDict, Field


class Resource(BaseModel):
    """Hold resolved identities and investigation resources."""

    model_config = ConfigDict(
        arbitrary_types_allowed=True,
        extra="forbid",
        str_strip_whitespace=True,
    )

    report_name: str | None = Field(default=None, min_length=1)
    report_id: str | None = Field(default=None, min_length=1)
    report_path: str | None = Field(default=None, min_length=1)
    testcase_name: str | None = Field(default=None, min_length=1)
    testcase_id: str | None = Field(default=None, min_length=1)
    testcase_run_id: str | None = Field(default=None, min_length=1)
    lookup_path: str | None = Field(default=None, min_length=1)
