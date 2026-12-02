from pydantic import BaseModel, Field


class ReportImageReference(BaseModel):
    """Identify a screenshot referenced by a testcase log."""

    file_path: str = Field(description="Exact image path from the report.")
    module_run_id: str
    module_name: str
    log_index: int | float
    log_level: str | None = None


class ImageInspectorContext(BaseModel):
    """Filesystem lookup scope and test-case identifiers."""

    lookup_path: str
    report_name: str
    test_case_name: str
    test_case_id: str
    test_case_run_id: str
    image_references: list[ReportImageReference] = Field(default_factory=list)
