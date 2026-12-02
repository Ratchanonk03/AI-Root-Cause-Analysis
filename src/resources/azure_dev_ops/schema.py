"""Independent scope, snapshot, and page data for work-item resources."""

from typing import Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
)

from config import WorkItemConfig


class WorkItemSearchCandidate(BaseModel):
    """Represent a compact work item search result."""

    wi_id: str
    target_version: str | None = None
    iteration_path: str | None = None
    wi_type: str | None = None
    title: str
    description_snippet: str | None = None
    matches_requested_scope: bool | None = None
    matched_release_fields: list[
        Literal["target_version", "iteration_path"]
    ] = Field(default_factory=list)
    matched_queries: list[str] = Field(default_factory=list)


class WorkItemSnapshot(BaseModel):
    """Hold fixed candidate membership and its discovery completeness."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: str
    as_of: str
    work_item_ids: list[int]
    complete: bool
    limitations: list[str] = Field(default_factory=list)


class WorkItemPage(BaseModel):
    """Hold a stable slice of snapshot IDs and eligible previews."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    snapshot_id: str
    page_number: int
    page_size: int
    items: list[WorkItemSearchCandidate]
    total_candidates: int
    total_pages: int
    next_page_number: int | None
    snapshot_complete: bool
    limitations: list[str] = Field(default_factory=list)


class WorkItemResourceContext(BaseModel):
    """Expose factual metadata without the complete ID inventory."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scope: WorkItemConfig
    snapshot_id: str
    snapshot_complete: bool
    total_candidates: int
    total_pages: int
    page_size: int
    limitations: list[str] = Field(default_factory=list)
