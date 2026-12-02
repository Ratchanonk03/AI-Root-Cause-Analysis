"""Own investigation-local work-item scope, retrieval, and factual caches."""

from __future__ import annotations

import asyncio
from math import ceil
from typing import TYPE_CHECKING, Any

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException

from config import WorkItemConfig
from resources.azure_dev_ops.utils import (
    DETAIL_FIELDS,
    _description_snippet,
    _release_metadata,
    _scope_failure,
    _scope_fields,
)

from .schema import (
    WorkItemPage,
    WorkItemResourceContext,
    WorkItemSearchCandidate,
    WorkItemSnapshot,
)

if TYPE_CHECKING:
    from resources.azure_dev_ops.mcp import AzureDevOpsMCP


class AzureDevOpsResources:
    """Provide scoped factual data without inspector-specific state."""

    def __init__(
        self,
        *,
        azure_dev_ops_mcp: AzureDevOpsMCP,
        scope: WorkItemConfig,
        page_size: int = 20,
    ) -> None:
        """Bind a borrowed transport and one immutable investigation scope.

        Args:
            azure_dev_ops_mcp (AzureDevOpsMCP): Caller-owned MCP adapter.
            scope (WorkItemConfig): Independently validated release scope.
            page_size (int, optional): IDs per page, from 1 to 200.
                Defaults to 20.
        Raises:
            ValueError: Scope or page size is invalid.
        """
        if type(page_size) is not int or not 1 <= page_size <= 200:
            raise ValueError("page_size must be an integer from 1 to 200.")
        self._mcp = azure_dev_ops_mcp
        self._scope = WorkItemConfig.model_validate(scope)
        self._page_size = page_size
        self._snapshot: WorkItemSnapshot | None = None
        self._ids: set[int] = set()
        self._pages: dict[int, WorkItemPage] = {}
        self._prepare_lock = asyncio.Lock()
        self._page_locks: dict[int, asyncio.Lock] = {}

    @property
    def scope(self) -> WorkItemConfig:
        """Expose the immutable scope.

        Returns:
            WorkItemConfig: Resource-owned validated scope.
        """
        return self._scope

    async def prepare(
        self,
        *,
        config: RunnableConfig | None = None,
    ) -> WorkItemSnapshot:
        """Prepare a stable ID index and the first nonempty page.

        Args:
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.
        Returns:
            WorkItemSnapshot: Detached candidate inventory.
        Raises:
            ToolException: Discovery or first-page retrieval fails.
        """
        async with self._prepare_lock:
            if self._snapshot is None:
                self._snapshot = await self._mcp.snapshot_work_item_ids(
                    self.scope.project,
                    self.scope.area_path,
                    target_version=self.scope.target_version,
                    iteration_path=self.scope.iteration_path,
                    version_field=self.scope.version_field,
                    config=config,
                )
                self._ids = set(self._snapshot.work_item_ids)
            if self._snapshot.work_item_ids:
                await self._load_page(1, config=config)
            return self._snapshot.model_copy(deep=True)

    async def get_page(
        self,
        page_number: int,
        *,
        config: RunnableConfig | None = None,
    ) -> WorkItemPage:
        """Read one fixed page and reuse previously fetched previews.

        Args:
            page_number (int): One-based page number.
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.
        Returns:
            WorkItemPage: Detached page data.
        Raises:
            ValueError: The page number is invalid or outside the snapshot.
            ToolException: Record retrieval fails.
        """
        if type(page_number) is not int or page_number < 1:
            raise ValueError("page_number must be a positive integer.")
        await self.prepare(config=config)
        return await self._load_page(page_number, config=config)

    async def _load_page(
        self,
        page_number: int,
        *,
        config: RunnableConfig | None,
    ) -> WorkItemPage:
        """Load a page without recursively entering preparation.

        Args:
            page_number (int): One-based page number.
            config (RunnableConfig | None): Invocation settings.
        Returns:
            WorkItemPage: Detached cached page.
        Raises:
            ValueError: The page does not exist.
            ToolException: Retrieval fails.
        """
        snapshot = self._require_snapshot()
        total = len(snapshot.work_item_ids)
        total_pages = ceil(total / self._page_size)
        if page_number > total_pages:
            raise ValueError("Requested work-item page does not exist.")
        lock = self._page_locks.setdefault(page_number, asyncio.Lock())
        async with lock:
            if page_number not in self._pages:
                start = (page_number - 1) * self._page_size
                ids = snapshot.work_item_ids[start : start + self._page_size]
                records = await self._mcp.fetch_work_item_records(
                    self.scope.project,
                    ids,
                    fields=[*_scope_fields(self.scope), "System.Description"],
                    config=config,
                )
                by_id = self._index_records(records, ids)
                items = []
                limitations = []
                for item_id in ids:
                    record = by_id.get(item_id)
                    if record is None:
                        limitations.append(
                            f"Work item {item_id} was unavailable."
                        )
                        continue
                    failure = _scope_failure(record, self.scope)
                    title = record["fields"].get("System.Title")
                    if failure is not None or not isinstance(title, str):
                        limitations.append(
                            f"Work item {item_id} was excluded: "
                            f"{failure or 'missing_title'}."
                        )
                        continue
                    snippet = _description_snippet(
                        record["fields"].get("System.Description"),
                    )
                    if snippet is None:
                        limitations.append(
                            f"Description unavailable for work item {item_id}."
                        )
                    wi_type = record["fields"].get("System.WorkItemType")
                    items.append(
                        WorkItemSearchCandidate(
                            wi_id=str(item_id),
                            title=title,
                            wi_type=wi_type
                            if isinstance(wi_type, str)
                            else None,
                            description_snippet=snippet,
                            **_release_metadata(record, self.scope),
                        )
                    )
                self._pages[page_number] = WorkItemPage(
                    snapshot_id=snapshot.snapshot_id,
                    page_number=page_number,
                    page_size=self._page_size,
                    items=items,
                    total_candidates=total,
                    total_pages=total_pages,
                    next_page_number=(
                        page_number + 1 if page_number < total_pages else None
                    ),
                    snapshot_complete=snapshot.complete,
                    limitations=limitations,
                )
            return self._pages[page_number].model_copy(deep=True)

    async def get_details(
        self,
        work_item_ids: list[int],
        *,
        config: RunnableConfig | None = None,
    ) -> dict[str, Any]:
        """Retrieve snapshot members and recheck all configured scope fields.

        Args:
            work_item_ids (list[int]): One to fifty positive work-item IDs.
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.
        Returns:
            dict[str, Any]: Details, excluded IDs, and retrieval limitations.
        Raises:
            ValueError: IDs are invalid.
            ToolException: Record retrieval fails.
        """
        if not 1 <= len(work_item_ids) <= 50 or any(
            type(value) is not int or value < 1 for value in work_item_ids
        ):
            raise ValueError("Provide one to fifty positive work-item IDs.")
        await self.prepare(config=config)
        requested = list(dict.fromkeys(work_item_ids))
        selected = [item_id for item_id in requested if item_id in self._ids]
        fields = list(
            dict.fromkeys([*_scope_fields(self.scope), *DETAIL_FIELDS])
        )
        records = (
            await self._mcp.fetch_work_item_records(
                self.scope.project,
                selected,
                fields=fields,
                config=config,
            )
            if selected
            else []
        )
        by_id = self._index_records(records, selected)
        items = []
        limitations = []
        for item_id in selected:
            record = by_id.get(item_id)
            if (
                record is None
                or _scope_failure(record, self.scope) is not None
            ):
                continue
            revision = record.get("rev")
            if type(revision) is not int or revision < 1:
                limitations.append(
                    f"Work item {item_id} lacked a valid revision."
                )
                continue
            items.append(
                {
                    "id": item_id,
                    "revision": revision,
                    "url": record.get("url"),
                    **_release_metadata(record, self.scope),
                    "fields": {
                        name: record["fields"][name]
                        for name in fields
                        if name in record["fields"]
                    },
                }
            )
        included = {item["id"] for item in items}
        excluded = [
            item_id for item_id in requested if item_id not in included
        ]
        if excluded:
            limitations.append(
                "Unavailable or out-of-scope work items were excluded: "
                f"{excluded}."
            )
        return {
            "items": items,
            "excluded_or_unavailable_ids": excluded,
            "limitations": limitations,
        }

    def get_context(self) -> WorkItemResourceContext:
        """Project prepared factual metadata without the full ID inventory.

        Returns:
            WorkItemResourceContext: Detached resource metadata.
        Raises:
            RuntimeError: The resource has not been prepared.
        """
        snapshot = self._require_snapshot()
        limitations = list(snapshot.limitations)
        for page in self._pages.values():
            limitations.extend(page.limitations)
        return WorkItemResourceContext(
            scope=self.scope,
            snapshot_id=snapshot.snapshot_id,
            snapshot_complete=snapshot.complete,
            total_candidates=len(snapshot.work_item_ids),
            total_pages=ceil(len(snapshot.work_item_ids) / self._page_size),
            page_size=self._page_size,
            limitations=list(dict.fromkeys(limitations)),
        )

    def get_tools(self) -> list[BaseTool]:
        """Expose tools bound to this resource without review policy.

        Returns:
            list[BaseTool]: Page and detail read tools.
        """
        from .tool import make_tools

        return make_tools(self)

    def _require_snapshot(self) -> WorkItemSnapshot:
        """Require a prepared resource.

        Returns:
            WorkItemSnapshot: Internal snapshot.
        Raises:
            RuntimeError: Preparation has not completed.
        """
        if self._snapshot is None:
            raise RuntimeError("Prepare the work-item resource first.")
        return self._snapshot

    @staticmethod
    def _index_records(
        records: list[dict[str, Any]],
        ids: list[int],
    ) -> dict[int, dict[str, Any]]:
        """Validate record identities before using transport data.

        Args:
            records (list[dict[str, Any]]): Transport records.
            ids (list[int]): Requested IDs.
        Returns:
            dict[int, dict[str, Any]]: Records indexed by ID.
        Raises:
            ToolException: Records are malformed, duplicated, or unrequested.
        """
        result = {}
        for record in records:
            if (
                not isinstance(record, dict)
                or type(record.get("id")) is not int
                or record["id"] not in ids
                or record["id"] in result
                or not isinstance(record.get("fields"), dict)
            ):
                raise ToolException("Invalid or unrequested work-item record.")
            result[record["id"]] = record
        return result
