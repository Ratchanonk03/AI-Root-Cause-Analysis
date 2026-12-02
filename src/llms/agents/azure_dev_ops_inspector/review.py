"""Track relevance decisions and full audit data for one inspection."""

import json
from copy import deepcopy
from typing import Any
from uuid import uuid4

from langchain_core.messages import BaseMessage, ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, ToolException

from llms.contracts import InspectorInput
from resources.azure_dev_ops.resource import AzureDevOpsResources
from resources.azure_dev_ops.schema import WorkItemPage, WorkItemSnapshot

from .schema import (
    WorkItemInspectionAudit,
    WorkItemPageAssessment,
    WorkItemPageReview,
)


class _WorkItemReview:
    """Keep request-specific assessments separate from shared factual data."""

    def __init__(
        self,
        resource: AzureDevOpsResources,
        request: InspectorInput,
        snapshot: WorkItemSnapshot,
        page: WorkItemPage | None,
    ) -> None:
        """Initialize an isolated inspection review.

        Args:
            resource (AzureDevOpsResources): Investigation-local resource.
            request (InspectorInput): Actual prepared request.
            snapshot (WorkItemSnapshot): Fixed discovery inventory.
            page (WorkItemPage | None): First page, or None for no candidates.
        """
        self.resource = resource
        self.request = request.model_copy(deep=True)
        self.snapshot = snapshot.model_copy(deep=True)
        self.current_page = page
        self.audit_id = str(uuid4())
        self.pages = [page] if page is not None else []
        self.reviews: dict[int, WorkItemPageReview] = {}
        self.detail_results: list[dict[str, Any]] = []
        self.messages: list[dict[str, Any]] = []
        self.model_calls = 0
        self.stop_limitations: list[str] = []

    def validate_assessment(self, assessment: WorkItemPageAssessment) -> None:
        """Validate the model's assessment against the currently shown page.

        Args:
            assessment (WorkItemPageAssessment): Supplied page assessment.
        Raises:
            ToolException: The page, summary, or shortlisted IDs are invalid.
        """
        if (
            self.current_page is None
            or assessment.page_number != self.current_page.page_number
            or not assessment.summary.strip()
        ):
            raise ToolException(
                "Assess the current page with a nonblank summary."
            )
        available = {int(item.wi_id) for item in self.current_page.items}
        ids = assessment.shortlisted_work_item_ids
        if any(
            type(item_id) is not int or item_id not in available
            for item_id in ids
        ):
            raise ToolException(
                "Shortlisted IDs must belong to the current page."
            )

    def record_assessment(self, assessment: WorkItemPageAssessment) -> None:
        """Combine an assessment with actual retrieval information.

        Args:
            assessment (WorkItemPageAssessment): Current page assessment.
        Raises:
            ToolException: The assessment is invalid.
        """
        self.validate_assessment(assessment)
        page = self.current_page
        inspected = {
            item["id"]
            for result in self.detail_results
            for item in result["items"]
        }
        self.reviews[page.page_number] = WorkItemPageReview(
            page_number=page.page_number,
            candidate_count=len(page.items),
            assessment=assessment.model_copy(deep=True),
            inspected_work_item_ids=[
                int(item.wi_id)
                for item in page.items
                if int(item.wi_id) in inspected
            ],
            limitations=list(page.limitations),
        )

    def get_tools(self) -> list[BaseTool]:
        """Apply inspector review policy to the resource's read operations.

        Returns:
            list[BaseTool]: Assessment-aware navigation and recorded details.
        """
        resource_tools = {
            tool.name: tool for tool in self.resource.get_tools()
        }

        async def next_work_item_page(
            assessment: WorkItemPageAssessment,
            config: RunnableConfig,
        ) -> dict[str, Any]:
            """Assess the current page and advance to the next scoped page.

            Args:
                assessment (WorkItemPageAssessment): Current relevance review.
                config (RunnableConfig): Invocation settings.
            Returns:
                dict[str, Any]: Next page and its coverage metadata.
            Raises:
                ToolException: Assessment or navigation is invalid.
            """
            self.validate_assessment(assessment)
            next_number = self.current_page.next_page_number
            if next_number is None:
                raise ToolException(
                    "No next page exists. Finalize with the current assessment."
                )
            try:
                page = await self.resource.get_page(next_number, config=config)
            except Exception:
                self.stop_limitations.append(
                    f"Work-item page {next_number} could not be retrieved."
                )
                raise
            self.record_assessment(assessment)
            self.current_page = page
            self.pages.append(page)
            return page.model_dump(mode="json")

        async def get_workitem_detail(
            work_item_ids: list[int],
            config: RunnableConfig,
        ) -> dict[str, Any]:
            """Read scoped details and retain the original result for auditing.

            Args:
                work_item_ids (list[int]): Snapshot members to inspect.
                config (RunnableConfig): Invocation settings.
            Returns:
                dict[str, Any]: Exact scoped detail response.
            """
            try:
                result = await resource_tools["get_workitem_detail"].ainvoke(
                    {"work_item_ids": work_item_ids},
                    config=config,
                )
            except Exception:
                self.stop_limitations.append(
                    f"Detail retrieval failed for work items {work_item_ids}."
                )
                raise
            self.detail_results.append(deepcopy(result))
            return result

        return [
            StructuredTool.from_function(
                coroutine=next_work_item_page,
                handle_tool_error=True,
            ),
            StructuredTool.from_function(
                coroutine=get_workitem_detail,
                args_schema=resource_tools["get_workitem_detail"].args_schema,
                handle_tool_error=True,
            ),
        ]

    def compact_messages(
        self,
        messages: list[BaseMessage],
        *,
        compact_details: bool,
    ) -> list[BaseMessage]:
        """Create a compact projection while retaining tool-call pairing.

        Args:
            messages (list[BaseMessage]): Full stored message history.
            compact_details (bool): Whether to compact unselected old details.
        Returns:
            list[BaseMessage]: Detached messages for one model invocation.
        """
        self.messages = [
            message.model_dump(mode="json") for message in messages
        ]
        pinned = {
            item_id
            for review in self.reviews.values()
            for item_id in review.assessment.shortlisted_work_item_ids
        }
        if self.current_page is not None:
            pinned.update(int(item.wi_id) for item in self.current_page.items)
        result = []
        for message in messages:
            projected = message.model_copy(deep=True)
            if (
                isinstance(message, ToolMessage)
                and message.status == "success"
            ):
                if message.name == "next_work_item_page":
                    projected = projected.model_copy(
                        update={
                            "content": (
                                "Page data is available in the current-page context; "
                                "previous pages have compact review records."
                            ),
                        }
                    )
                elif compact_details and message.name == "get_workitem_detail":
                    try:
                        payload = json.loads(message.text)
                    except (TypeError, ValueError):
                        result.append(projected)
                        continue
                    if isinstance(payload, dict) and isinstance(
                        payload.get("items"), list
                    ):
                        retained = [
                            item
                            for item in payload["items"]
                            if item.get("id") in pinned
                        ]
                        projected = projected.model_copy(
                            update={
                                "content": json.dumps(
                                    {
                                        **payload,
                                        "items": retained,
                                        "compaction_note": (
                                            "Other raw details remain in the audit."
                                        ),
                                    },
                                    ensure_ascii=False,
                                ),
                            }
                        )
            result.append(projected)
        return result

    def record_model_response(self, response: Any) -> None:
        """Retain the latest response even if a budget guard rejects it.

        Args:
            response (Any): Framework model response.
        """
        self.messages.extend(
            message.model_dump(mode="json") for message in response.result
        )

    def limitations(self) -> list[str]:
        """Collect observed limitations and honest review coverage.

        Returns:
            list[str]: Deduplicated limitations for the current request.
        """
        result = [
            *self.resource.get_context().limitations,
            *self.stop_limitations,
        ]
        for details in self.detail_results:
            result.extend(details["limitations"])
        total_pages = self.resource.get_context().total_pages
        unread = total_pages - len(self.pages)
        if unread:
            result.append(f"{unread} work-item pages remained unread.")
        if (
            self.current_page is not None
            and self.current_page.page_number not in self.reviews
        ):
            result.append(
                "The current page has no completed relevance assessment."
            )
        return list(dict.fromkeys(result))

    def build_audit(self) -> WorkItemInspectionAudit:
        """Detach the complete audit from mutable invocation state.

        Returns:
            WorkItemInspectionAudit: Complete request-local inspection record.
        """
        return WorkItemInspectionAudit(
            audit_id=self.audit_id,
            snapshot=self.snapshot,
            request=self.request,
            delivered_pages=self.pages,
            page_reviews=list(self.reviews.values()),
            detail_results=self.detail_results,
            messages=self.messages,
            limitations=self.limitations(),
        ).model_copy(deep=True)
