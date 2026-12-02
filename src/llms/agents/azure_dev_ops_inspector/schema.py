"""Inspector contracts and request-local work-item review records."""

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from llms.contracts import EvidenceResponse, InspectorInput
from resources.azure_dev_ops.resource import AzureDevOpsResources
from resources.azure_dev_ops.schema import WorkItemPage, WorkItemSnapshot


class AzureDevOpsInspectorContext(BaseModel):
    """Reference factual resources without duplicating their scope."""

    model_config = ConfigDict(arbitrary_types_allowed=True, extra="forbid")
    resource: AzureDevOpsResources = Field(exclude=True, repr=False)


class WorkItemPageAssessment(BaseModel):
    """Record the model's relevance assessment of the current page."""

    model_config = ConfigDict(extra="forbid")
    page_number: int = Field(ge=1, strict=True)
    summary: str = Field(min_length=1, max_length=512)
    shortlisted_work_item_ids: list[int] = Field(default_factory=list)


class WorkItemPageReview(BaseModel):
    """Combine a model assessment with code-observed retrieval facts."""

    page_number: int
    candidate_count: int
    assessment: WorkItemPageAssessment
    inspected_work_item_ids: list[int]
    limitations: list[str]


class WorkItemInspectionAudit(BaseModel):
    """Retain complete request-local records outside model-facing results."""

    audit_id: str
    snapshot: WorkItemSnapshot
    request: InspectorInput
    delivered_pages: list[WorkItemPage]
    page_reviews: list[WorkItemPageReview]
    detail_results: list[dict[str, Any]]
    messages: list[dict[str, Any]]
    limitations: list[str]


class AzureDevOpsInspectorResult(EvidenceResponse):
    """Return evidence while keeping the complete audit out of prompts."""

    audit: WorkItemInspectionAudit = Field(exclude=True, repr=False)


class _AzureDevOpsInspectorOutput(EvidenceResponse):
    """Include the final page assessment in the normal structured answer."""

    page_assessment: WorkItemPageAssessment | None = None
