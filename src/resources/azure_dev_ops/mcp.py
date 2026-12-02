from __future__ import annotations

import asyncio
import logging
import shutil
import subprocess
from collections.abc import Sequence
from copy import deepcopy
from datetime import datetime
from functools import wraps
from pathlib import Path
from typing import Any, Literal, TypeAlias
from uuid import uuid4

from fastmcp.client.transports import StdioTransport
from frozendict import frozendict
from langchain.mcp import MCPAdapter
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from langchain_core.utils.pydantic import model_json_schema
from mcp.client.caching import CacheMode

from resources.azure_dev_ops.schema import WorkItemSnapshot
from utils import common

logger = logging.getLogger(__name__)


Toolset: TypeAlias = Literal[
    "core",
    "work",
    "work-items",
    "search",
    "test-plans",
    "repositories",
    "wiki",
    "pipelines",
    "advanced-security",
]

AuthMethod: TypeAlias = Literal["interactive", "azcli", "env", "envvar", "pat"]

# Explicit membership from the local server's docs/TOOLSET.md. Selection is
# independent of the read-only policy and includes modifying tools as well.
TOOLSET_TOOLS: frozendict[str, tuple[str, ...]] = frozendict(
    {
        "core": (
            "core_list_projects",
            "core_list_project_teams",
            "core_get_identity_ids",
        ),
        "work": ("work", "work_iteration_write", "work_capacity_write"),
        "work-items": (
            "wit_work_item",
            "wit_work_item_write",
            "wit_work_item_comment_write",
            "wit_work_item_link_write",
            "wit_query",
            "wit_backlog",
            "wit_work_item_attachment",
            "wit_work_item_attachment_upload",
            "wit_work_item_attachment_link",
        ),
        "repositories": (
            "repo_repository",
            "repo_pull_request",
            "repo_pull_request_org",
            "repo_pull_request_thread",
            "repo_branch",
            "repo_file",
            "repo_file_write",
            "repo_search_commits",
            "repo_pull_request_write",
            "repo_pull_request_thread_write",
            "repo_create_branch",
        ),
        "pipelines": (
            "pipelines_build",
            "pipelines_build_log",
            "pipelines_definition",
            "pipelines_run",
            "pipelines_artifact",
            "pipelines_write",
        ),
        "test-plans": (
            "testplan",
            "testplan_show_test_results_from_build_id",
            "testplan_test_plan_write",
            "testplan_test_suite_write",
            "testplan_test_case_write",
        ),
        "wiki": ("wiki", "wiki_upsert_page"),
        "search": ("search_code", "search_wiki", "search_workitem"),
        "advanced-security": ("advsec_get_alerts", "advsec_get_alert_details"),
    }
)

# Reviewed against microsoft/azure-devops-mcp/docs/TOOLSET.md. Unknown tools
# and actions are deliberately unavailable in the new adapter's read-only mode.
READ_ONLY_TOOLS = frozenset(
    {
        "core_list_projects",
        "core_list_project_teams",
        "core_get_identity_ids",
        "search_code",
        "search_wiki",
        "search_workitem",
        "wit_work_item_attachment",
        "repo_pull_request_org",
        "repo_search_commits",
        "testplan_show_test_results_from_build_id",
        "advsec_get_alerts",
        "advsec_get_alert_details",
    }
)

READ_ONLY_ACTIONS: frozendict[str, tuple[str, ...]] = frozendict(
    {
        "work": (
            "list_iterations",
            "list_team_iterations",
            "get_team_settings",
            "get_team_capacity",
            "get_iteration_capacities",
        ),
        "wit_work_item": (
            "get",
            "get_batch",
            "list_comments",
            "my",
            "list_revisions",
            "list_for_iteration",
            "get_type",
        ),
        "wit_query": ("get", "get_results", "wiql"),
        "wit_backlog": ("list", "list_work_items"),
        "repo_repository": ("get", "list"),
        "repo_pull_request": ("get", "list", "list_by_commits"),
        "repo_pull_request_thread": ("list", "list_comments"),
        "repo_branch": ("get", "list", "list_mine"),
        "repo_file": ("get_content", "list_directory"),
        "pipelines_build": ("list", "get_status", "get_changes"),
        "pipelines_build_log": ("list", "get_content"),
        "pipelines_definition": ("list", "list_revisions"),
        "pipelines_run": ("get", "list"),
        "pipelines_artifact": ("list", "download"),
        "testplan": ("list_plans", "list_suites", "list_cases"),
        "wiki": (
            "list_wikis",
            "get_wiki",
            "list_pages",
            "get_page",
            "get_page_content",
        ),
    }
)


class AzureDevOpsMCP(MCPAdapter):
    """Manage Azure DevOps MCP connections and tool selection."""

    def __init__(
        self,
        *,
        organization: str,
        auth_method: AuthMethod = "azcli",
        log_file: Path | None = None,
    ) -> None:
        """Configure the local MCP server with every toolset enabled.

        Args:
            organization (str): Organization from the application context.
            auth_method (AuthMethod): Authentication method used by the
                server.
            log_file (Path | None, optional): File receiving MCP server
                stderr. Uses the current stderr stream when None.
                Defaults to None.

        Raises:
            ValueError: If the organization or authentication is invalid.
            RuntimeError: If npx or required Azure CLI authentication is
                unavailable.
        """
        if not organization.strip():
            raise ValueError("Azure DevOps organization cannot be empty")

        _validate_auth_method(auth_method)
        npx_command = shutil.which("npx")

        if npx_command is None:
            raise RuntimeError("npx is not installed or available in PATH")

        self._discovered_tools: list[BaseTool] | None = None
        self._discovery_lock = asyncio.Lock()

        super().__init__(
            StdioTransport(
                command=npx_command,
                args=[
                    "-y",
                    "@azure-devops/mcp",
                    organization,
                    "--authentication",
                    auth_method,
                    "-d",
                    "all",
                ],
                keep_alive=False,
                log_file=log_file,
            )
        )

    async def snapshot_work_item_ids(
        self,
        project: str,
        area_path: str,
        *,
        target_version: str | None = None,
        iteration_path: str | None = None,
        version_field: str = "Custom.TargetVersion",
        config: RunnableConfig | None = None,
    ) -> WorkItemSnapshot:
        """Gather a stable ID index using successive historical WIQL queries.

        Args:
            project (str): Required project.
            area_path (str): Required area prefix.
            target_version (str | None, optional): Version filter.
                Defaults to None.
            iteration_path (str | None, optional): Iteration filter.
                Defaults to None.
            version_field (str, optional): Version field reference.
                Defaults to "Custom.TargetVersion".
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.
        Returns:
            WorkItemSnapshot: Fixed ID inventory with completeness metadata.
        Raises:
            ValueError: Scope values are invalid.
            ToolException: Initial discovery or pagination is invalid.
        """
        from .utils import _call_mcp_json, _make_search_scope, _scope_query

        scope = _make_search_scope(
            project,
            area_path,
            target_version,
            iteration_path,
            version_field,
        )
        discovered = {
            tool.name: tool for tool in await self._discover_tools("use")
        }
        if "wit_query" not in discovered:
            raise ToolException("Required wit_query MCP tool is unavailable.")
        tool = self._prepare_tool(discovered["wit_query"], True)
        base = _scope_query(scope).rsplit(" ORDER BY ", 1)[0]
        ids: list[int] = []
        seen: set[int] = set()
        after_id = None
        as_of = None
        complete = False
        limitations = []
        while True:
            query = base
            if after_id is not None:
                query += f" AND [System.Id] > {after_id}"
            query += " ORDER BY [System.Id] ASC"
            if as_of is not None:
                query += f" ASOF '{as_of}'"
            try:
                payload = await _call_mcp_json(
                    tool,
                    {
                        "action": "wiql",
                        "project": project,
                        "wiql": query,
                        "top": 1000,
                        "timePrecision": True,
                    },
                    config=config,
                )
            except ToolException:
                if not ids:
                    raise
                limitations.append(
                    "Candidate snapshot retrieval stopped before completion."
                )
                break
            if not isinstance(payload, dict):
                raise ToolException("WIQL returned an invalid result.")
            if as_of is None:
                timestamp = payload.get("asOf")
                try:
                    parsed = datetime.fromisoformat(timestamp)
                except (TypeError, ValueError) as exc:
                    raise ToolException(
                        "WIQL did not return a valid snapshot timestamp."
                    ) from exc
                if parsed.tzinfo is None:
                    raise ToolException("Snapshot timestamp must include UTC.")
                as_of = parsed.isoformat()
            references = payload.get("workItems")
            if not isinstance(references, list):
                raise ToolException("WIQL omitted its work-item references.")
            batch = []
            for reference in references:
                item_id = (
                    reference.get("id")
                    if isinstance(reference, dict)
                    else None
                )
                if type(item_id) is not int or item_id <= 0:
                    raise ToolException(
                        "WIQL returned an invalid work-item ID."
                    )
                batch.append(item_id)
            if batch != sorted(set(batch)) or any(
                item_id in seen
                or (after_id is not None and item_id <= after_id)
                for item_id in batch
            ):
                raise ToolException(
                    "Candidate pagination did not advance consistently."
                )
            ids.extend(batch)
            seen.update(batch)
            if len(batch) < 1000:
                complete = True
                break
            after_id = batch[-1]
        return WorkItemSnapshot(
            snapshot_id=str(uuid4()),
            as_of=as_of,
            work_item_ids=ids,
            complete=complete,
            limitations=limitations,
        )

    async def fetch_work_item_records(
        self,
        project: str,
        work_item_ids: list[int],
        *,
        fields: list[str],
        config: RunnableConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Read requested records through guarded MCP batch operations.

        Args:
            project (str): Project containing the requested records.
            work_item_ids (list[int]): Positive work-item IDs.
            fields (list[str]): Field reference names to retrieve.
            config (RunnableConfig | None, optional): Invocation settings.
                Defaults to None.
        Returns:
            list[dict[str, Any]]: Returned records in requested order.
        Raises:
            ValueError: IDs or fields are invalid.
            ToolException: Retrieval fails or returns invalid records.
        """
        from .utils import _fetch_work_items

        if any(
            type(value) is not int or value <= 0 for value in work_item_ids
        ):
            raise ValueError("Work-item IDs must be positive integers.")
        if not fields or any(
            not isinstance(value, str) or not value for value in fields
        ):
            raise ValueError("Field names must be nonblank strings.")
        if not work_item_ids:
            return []
        discovered = {
            tool.name: tool for tool in await self._discover_tools("use")
        }
        if "wit_work_item" not in discovered:
            raise ToolException(
                "Required wit_work_item MCP tool is unavailable."
            )
        tool = self._prepare_tool(discovered["wit_work_item"], True)
        ids = list(dict.fromkeys(work_item_ids))
        records = []
        for offset in range(0, len(ids), 200):
            records.extend(
                await _fetch_work_items(
                    tool,
                    ids[offset : offset + 200],
                    fields,
                    project=project,
                    config=config,
                )
            )
        return records

    async def list_tools(
        self,
        *,
        toolsets: Sequence[Toolset] | Literal["all"] = ("core",),
        read_only: bool = False,
        cache_mode: CacheMode = "use",
    ) -> list[BaseTool]:
        """Return prepared copies of selected MCP tools.

        Args:
            toolsets (Sequence[Toolset] | Literal["all"]): Toolsets to
                select locally. Defaults to core only. Use "all" for
                every discovered tool or an empty sequence for none.
            read_only (bool): Whether to expose only approved reads.
            cache_mode (CacheMode): Discovery cache behavior.

        Raises:
            TypeError: If toolsets have an invalid type.
            ValueError: If configuration or an action schema is invalid.

        Returns:
            list[BaseTool]: Prepared copies of the selected tools.
        """
        if toolsets != "all":
            if isinstance(toolsets, (str, bytes)) or not isinstance(
                toolsets, Sequence
            ):
                raise TypeError(
                    'toolsets must be a sequence of names or "all"'
                )
            # Snapshot the selection before awaiting shared discovery.
            toolsets = list(toolsets)
            _validate_toolset(toolsets)

        discovered = await self._discover_tools(cache_mode)
        selected = self._select_tools(discovered, read_only, toolsets)
        return [self._prepare_tool(tool, read_only) for tool in selected]

    async def _discover_tools(self, cache_mode: CacheMode) -> list[BaseTool]:
        """Load tool definitions using the requested cache behavior.

        Args:
            cache_mode (CacheMode): Reuse, refresh, or bypass discovery.

        Raises:
            ValueError: If the cache mode is unsupported.

        Returns:
            list[BaseTool]: Cached or newly discovered tool definitions.
        """
        if cache_mode not in {"use", "refresh", "bypass"}:
            raise ValueError(f"Unsupported cache mode: {cache_mode}")

        async with self._discovery_lock:
            if cache_mode == "use" and self._discovered_tools is not None:
                return self._discovered_tools

            discovered = await super().list_tools(cache_mode=cache_mode)
            if cache_mode != "bypass":
                self._discovered_tools = discovered

            return discovered

    @staticmethod
    def _select_tools(
        tools: list[BaseTool],
        read_only: bool,
        toolsets: Sequence[Toolset] | Literal["all"],
    ) -> list[BaseTool]:
        """Select tools by toolset membership and the read-only policy.

        Args:
            tools (list[BaseTool]): Discovered tool definitions.
            read_only (bool): Whether to exclude unapproved tools.
            toolsets (Sequence[Toolset] | Literal["all"]): Validated
                toolsets to include, or "all" to skip toolset filtering.

        Returns:
            list[BaseTool]: Tool definitions eligible for preparation.
        """
        names = (
            None
            if toolsets == "all"
            else {
                name for toolset in toolsets for name in TOOLSET_TOOLS[toolset]
            }
        )
        return [
            tool
            for tool in tools
            if (names is None or tool.name in names)
            and (
                not read_only
                or tool.name in READ_ONLY_TOOLS
                or tool.name in READ_ONLY_ACTIONS
            )
        ]

    @classmethod
    def _prepare_tool(
        cls,
        tool: BaseTool,
        read_only: bool,
    ) -> BaseTool:
        """Copy a source tool and apply read-only restrictions.

        Args:
            tool (BaseTool): Selected tool definition.
            read_only (bool): Whether to restrict allowed actions.

        Raises:
            TypeError: If the source cannot support action restrictions.
            ValueError: If the action schema has no recognized reads.

        Returns:
            BaseTool: Prepared tool isolated from the discovery cache.
        """
        copied = tool.model_copy(deep=False)
        if isinstance(copied.args_schema, dict):
            copied.args_schema = deepcopy(copied.args_schema)

        if read_only and tool.name in READ_ONLY_ACTIONS:
            copied = cls._restrict_read_actions(
                copied, READ_ONLY_ACTIONS[tool.name]
            )

        return copied

    @staticmethod
    def _restrict_read_actions(
        tool: BaseTool, allowed: tuple[str, ...]
    ) -> StructuredTool:
        """Restrict a tool's action schema and async execution.

        Args:
            tool (BaseTool): Tool whose action argument must be
                restricted.
            allowed (tuple[str, ...]): Documented read-only actions.

        Raises:
            TypeError: If the tool is not an async StructuredTool.
            ValueError: If its action schema has no recognized read
                actions.

        Returns:
            StructuredTool: Tool guarded against disallowed actions.
        """
        if not isinstance(tool, StructuredTool) or tool.coroutine is None:
            raise TypeError(f"{tool.name} must be an async StructuredTool")

        schema = deepcopy(
            tool.args_schema
            if isinstance(tool.args_schema, dict)
            else model_json_schema(tool.args_schema)
        )

        action_schema = schema.get("properties", {}).get("action")

        if not isinstance(action_schema, dict):
            raise ValueError(f"{tool.name} has no action schema")

        declared = action_schema.get("enum")
        actions = (
            set(allowed).intersection(declared)
            if isinstance(declared, list)
            else set(allowed)
        )

        if not actions:
            raise ValueError(f"{tool.name} has no recognized read actions")

        schema["properties"]["action"] = {
            "type": "string",
            "enum": sorted(actions),
            "description": "Read-only operation to perform.",
        }

        required = schema.setdefault("required", [])

        if "action" not in required:
            required.append("action")

        original = tool.coroutine

        @wraps(original)
        async def guarded(*args: Any, **kwargs: Any) -> Any:
            """Reject disallowed actions before invoking MCP.

            Args:
                *args (Any): Positional arguments for the original tool.
                **kwargs (Any): Named arguments containing the action.

            Raises:
                ToolException: If the action is missing or is not
                    read-only.

            Returns:
                Any: The original tool result.
            """
            action = kwargs.get("action")
            if not isinstance(action, str) or action not in actions:
                raise ToolException(
                    f"{tool.name}: action {action!r} is not permitted "
                    "in read-only mode. "
                    f"Allowed actions: {', '.join(sorted(actions))}"
                )
            return await original(*args, **kwargs)

        return tool.model_copy(
            update={"args_schema": schema, "coroutine": guarded}
        )


def _validate_toolset(
    toolset_list: list[Toolset] | Literal["all"],
) -> bool:
    """Validate the configuration for an Azure DevOps toolset.

    Args:
        toolset_list (list[Toolset] | Literal["all"]): Toolsets to
            include.

    Raises:
        TypeError: If the toolset list is neither a list nor "all".
        ValueError: If the toolset list contains invalid toolsets.

    Returns:
        bool: True if the toolset configuration is valid.
    """
    if toolset_list == "all":
        return True

    if not isinstance(toolset_list, list):
        raise TypeError(
            "toolset_list must be a list of allowed toolsets or 'all'."
        )

    allowed_toolsets = {
        "core",
        "work",
        "work-items",
        "search",
        "test-plans",
        "repositories",
        "wiki",
        "pipelines",
        "advanced-security",
    }

    invalid_toolsets = [
        toolset for toolset in toolset_list if toolset not in allowed_toolsets
    ]

    if invalid_toolsets:
        raise ValueError(
            f"Invalid toolsets: {invalid_toolsets}. "
            f"Must be selected from {sorted(allowed_toolsets)}."
        )

    return True


def _validate_auth_method(auth_method: AuthMethod) -> None:
    """Validate an Azure DevOps authentication method.

    Args:
        auth_method (AuthMethod): The authentication method to validate.

    Raises:
        ValueError: If the authentication method is not valid.
        RuntimeError: If the authentication method is not properly
            configured.
    """

    match auth_method:
        case "interactive":
            # The server handles browser authentication when it starts.
            return

        case "azcli":
            az_command = shutil.which("az")

            if az_command is None:
                raise RuntimeError(
                    "Azure CLI is not installed or is not available in PATH."
                )

            result = subprocess.run(
                [az_command, "account", "show"],
                capture_output=True,
                text=True,
                check=False,
            )

            if result.returncode != 0:
                raise RuntimeError(
                    "Azure CLI is installed, but no active login was found. "
                    "Run `az login` first."
                )

        case "env":
            # This validates the common local service-principal configuration.
            common.validate_required_environment_variables(
                "AZURE_TENANT_ID",
                "AZURE_CLIENT_ID",
                "AZURE_CLIENT_SECRET",
            )

        case "envvar":
            common.validate_required_environment_variables(
                "ADO_MCP_AUTH_TOKEN"
            )

        case "pat":
            common.validate_required_environment_variables(
                "PERSONAL_ACCESS_TOKEN"
            )

        case _:
            raise ValueError(
                f"{auth_method!r} is not a valid authentication method. "
                "Please use one of 'interactive', 'azcli', 'env', "
                "'envvar', or 'pat'."
            )
