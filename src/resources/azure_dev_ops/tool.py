"""Create factual read tools owned by an Azure DevOps resource."""

from __future__ import annotations

from typing import TYPE_CHECKING, Annotated

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool
from pydantic import Field

if TYPE_CHECKING:
    from .resource import AzureDevOpsResources


def make_tools(resource: AzureDevOpsResources) -> list[BaseTool]:
    """Bind independent page and detail operations to one resource.

    Args:
        resource (AzureDevOpsResources): Investigation-local factual resource.
    Returns:
        list[BaseTool]: Read-only resource tools.
    """

    async def get_work_item_page(
        page_number: Annotated[int, Field(strict=True, ge=1)],
        config: RunnableConfig,
    ) -> dict:
        """Read one stable page of scoped work-item previews.

        Args:
            page_number (int): One-based page number.
            config (RunnableConfig): Invocation settings.
        Returns:
            dict: Page previews and factual coverage information.
        """
        page = await resource.get_page(page_number, config=config)
        return page.model_dump(mode="json")

    async def get_workitem_detail(
        work_item_ids: Annotated[
            list[Annotated[int, Field(strict=True, gt=0)]],
            Field(min_length=1, max_length=50),
        ],
        config: RunnableConfig,
    ) -> dict:
        """Read selected snapshot members, enforcing every release filter.

        Args:
            work_item_ids (list[int]): One to fifty candidate IDs.
            config (RunnableConfig): Invocation settings.
        Returns:
            dict: Scoped details, revisions, exclusions, and limitations.
        """
        return await resource.get_details(work_item_ids, config=config)

    return [
        StructuredTool.from_function(coroutine=get_work_item_page),
        StructuredTool.from_function(coroutine=get_workitem_detail),
    ]
