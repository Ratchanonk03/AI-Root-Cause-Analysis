"""Parsing, query construction, and scope checks for MCP wrappers."""

import json
import re
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from bs4 import BeautifulSoup
from langchain.messages import ToolMessage
from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, ToolException

from config import WorkItemConfig, _version_prefix


@dataclass(frozen=True)
class _SearchScope:
    """Hold validated values for an internal scoped search."""

    project: str
    area_path: str
    target_version: str | None
    iteration_path: str | None
    version_field: str


def _make_search_scope(
    project: str,
    area_path: str,
    target_version: str | None,
    iteration_path: str | None,
    version_field: str,
) -> _SearchScope:
    """Validate plain search arguments and return internal scope values.

    Args:
        project (str): Azure DevOps project.
        area_path (str): Required area-path prefix.
        target_version (str | None): Exact version or version family.
        iteration_path (str | None): Exact iteration path.
        version_field (str): Target-version reference name.
    Returns:
        _SearchScope: Validated internal search values.
    Raises:
        ValueError: Search arguments are invalid.
    """
    if not isinstance(project, str) or not project.strip():
        raise ValueError("project must not be blank.")
    if not isinstance(area_path, str) or not area_path.strip():
        raise ValueError("area_path must not be blank.")
    if target_version is None and iteration_path is None:
        raise ValueError("Provide target_version, iteration_path, or both.")
    for name, value in (
        ("target_version", target_version),
        ("iteration_path", iteration_path),
    ):
        if value is not None and (
            not isinstance(value, str) or not value.strip()
        ):
            raise ValueError(f"{name} must not be blank.")
    if target_version is not None:
        _version_prefix(target_version)
    if not isinstance(version_field, str) or not re.fullmatch(
        r"[A-Za-z_][A-Za-z0-9_.]*", version_field
    ):
        raise ValueError("Invalid version-field reference name.")
    return _SearchScope(
        project=project.strip(),
        area_path=area_path.strip(),
        target_version=(
            target_version.strip() if target_version is not None else None
        ),
        iteration_path=(
            iteration_path.strip() if iteration_path is not None else None
        ),
        version_field=version_field,
    )


DETAIL_FIELDS = (
    "System.WorkItemType",
    "System.State",
    "System.Description",
    "Microsoft.VSTS.Common.AcceptanceCriteria",
    "System.Tags",
    "System.ChangedDate",
)


def _get_response_text(response: Any) -> str:
    """Extract text from an MCP tool response.

    Args:
        response (Any): Text, content blocks, or a tool message.

    Returns:
        str: Extracted response text.

    Raises:
        ValueError: The response format is unsupported.
    """
    if isinstance(response, ToolMessage):
        response = response.content
    if isinstance(response, dict):
        response = response.get("content", [])
    if isinstance(response, list):
        response = "\n".join(
            block["text"]
            for block in response
            if isinstance(block, dict)
            and block.get("type") == "text"
            and isinstance(block.get("text"), str)
        )
    if not isinstance(response, str):
        raise ValueError("Unexpected MCP response format")
    return response


def _get_content_bounds(text: str) -> tuple[int, int]:
    """Locate content inside MCP untrusted-content delimiters.

    Args:
        text (str): Response text containing MCP delimiters.

    Returns:
        tuple[int, int]: Content start and closing-delimiter positions.

    Raises:
        ValueError: Required delimiters are missing or invalid.
    """
    opening = re.search(r"<<([a-fA-F0-9]{32})>>", text)
    if opening is None:
        raise ValueError("MCP untrusted-content header is missing")
    header_end = text.find(opening.group(0), opening.end())
    if header_end == -1:
        raise ValueError("Incomplete MCP untrusted-content header")
    header_end += len(opening.group(0))
    closing_start = text.rfind(f"<</{opening.group(1)}>>")
    if closing_start < header_end:
        raise ValueError("MCP closing delimiter is missing")
    return header_end, closing_start


def matches_target_version(
    stored_version: str | None,
    requested_version: str,
) -> bool:
    """Match an exact version or a numeric version-family pattern.

    Args:
        stored_version (str | None): Retrieved target-version value.
        requested_version (str): Exact version or trailing-x pattern.

    Returns:
        bool: Whether the stored value matches the requested version.

    Raises:
        ValueError: The requested version pattern is invalid.
    """
    prefix = _version_prefix(requested_version)
    if stored_version is None:
        return False
    stored = stored_version.strip()
    if prefix is not None:
        return stored == prefix[:-1] or stored.startswith(prefix)
    return stored == requested_version.strip()


def _wiql_literal(value: str) -> str:
    if "\n" in value or "\r" in value:
        raise ToolException("WIQL filter values must not contain line breaks.")
    if "'" not in value:
        return "'" + value + "'"
    if '"' not in value:
        return '"' + value + '"'
    raise ToolException(
        "WIQL filter values containing both quote styles are not supported."
    )


def _scope_fields(
    context: WorkItemConfig | _SearchScope,
) -> list[str]:
    fields = [
        "System.Id",
        "System.Title",
        "System.WorkItemType",
        "System.TeamProject",
        "System.AreaPath",
        "System.IterationPath",
    ]
    fields.append(context.version_field)
    return list(dict.fromkeys(fields))


def _scope_query(
    context: WorkItemConfig | _SearchScope,
) -> str:
    clauses = [
        "[System.TeamProject] = " + _wiql_literal(context.project),
        "[System.AreaPath] UNDER " + _wiql_literal(context.area_path),
    ]
    release_conditions = []
    if context.iteration_path is not None:
        release_conditions.append(
            "[System.IterationPath] = " + _wiql_literal(context.iteration_path)
        )
    if context.target_version is not None:
        prefix = _version_prefix(context.target_version)
        field = f"[{context.version_field}]"
        if prefix is None:
            release_conditions.append(
                f"{field} = {_wiql_literal(context.target_version)}"
            )
        else:
            base = _wiql_literal(prefix[:-1])
            descendants = _wiql_literal(prefix)
            release_conditions.append(
                f"({field} = {base} OR {field} CONTAINS {descendants})"
            )
    release_clause = (
        release_conditions[0]
        if len(release_conditions) == 1
        else "(" + " AND ".join(release_conditions) + ")"
    )
    clauses.append(release_clause)
    return (
        "SELECT [System.Id] FROM WorkItems WHERE "
        + " AND ".join(clauses)
        + " ORDER BY [System.ChangedDate] DESC, [System.Id] DESC"
    )


async def _call_mcp_json(
    tool: BaseTool,
    arguments: dict[str, Any],
    *,
    config: RunnableConfig | None = None,
) -> Any:
    response = await tool.ainvoke(
        {
            "name": tool.name,
            "args": arguments,
            "id": uuid4().hex,
            "type": "tool_call",
        },
        config=config,
    )
    if not isinstance(response, ToolMessage):
        raise ToolException(
            f"{tool.name} returned an unexpected response type."
        )
    try:
        text = _get_response_text(response)
    except ValueError as error:
        raise ToolException(
            f"{tool.name} returned unsupported content."
        ) from error
    if response.status == "error":
        raise ToolException(text)
    try:
        if text.lstrip().startswith("<<"):
            start, end = _get_content_bounds(text)
            text = text[start:end]
        return json.loads(text.strip())
    except (ValueError, TypeError) as error:
        raise ToolException(
            f"{tool.name} returned invalid JSON content."
        ) from error


async def _fetch_work_items(
    tool: BaseTool,
    work_item_ids: list[int],
    fields: list[str],
    *,
    project: str | None = None,
    config: RunnableConfig | None = None,
) -> list[dict[str, Any]]:
    if not work_item_ids:
        return []
    if project is None:
        raise ValueError("A project is required for batch retrieval.")
    requested_ids = list(dict.fromkeys(work_item_ids))
    payload = await _call_mcp_json(
        tool,
        {
            "action": "get_batch",
            "project": project,
            "ids": requested_ids,
            "fields": fields,
        },
        config=config,
    )
    if not isinstance(payload, list):
        raise ToolException(
            "get_batch returned an unexpected response structure."
        )
    records = {}
    for record in payload:
        if (
            not isinstance(record, dict)
            or type(record.get("id")) is not int
            or not isinstance(record.get("fields"), dict)
        ):
            raise ToolException(
                "get_batch returned an invalid work-item record."
            )
        item_id = record["id"]
        if item_id not in requested_ids:
            raise ToolException(
                "get_batch returned an unrequested work-item ID."
            )
        records[item_id] = record
    return [
        records[item_id] for item_id in requested_ids if item_id in records
    ]


def _project_area_failure(
    record: dict[str, Any],
    context: WorkItemConfig | _SearchScope,
) -> str | None:
    """Check project and area membership without filtering releases.

    Args:
        record (dict[str, Any]): Retrieved work item.
        context (WorkItemConfig): Required project and area.

    Returns:
        str | None: Failure reason, or None for an allowed item.
    """
    fields = {
        name.casefold(): value for name, value in record["fields"].items()
    }
    required = ["System.TeamProject", "System.AreaPath"]
    if any(
        not isinstance(fields.get(name.casefold()), str) for name in required
    ):
        return "missing_scope_fields"
    project = fields["system.teamproject"]
    area = fields["system.areapath"].rstrip("\\").casefold()
    prefix = context.area_path.rstrip("\\").casefold()
    if project.casefold() != context.project.casefold():
        return "outside_scope"
    if area != prefix and not area.startswith(prefix + "\\"):
        return "outside_scope"
    return None


def _release_metadata(
    record: dict[str, Any],
    context: WorkItemConfig | _SearchScope,
) -> dict[str, Any]:
    """Describe release values and their match to the requested scope.

    Args:
        record (dict[str, Any]): Retrieved work item.
        context (WorkItemConfig): Requested search scope.

    Returns:
        dict[str, Any]: Version, iteration, and nullable scope match.
    """
    fields = {
        name.casefold(): value for name, value in record["fields"].items()
    }

    def text_value(name: str) -> str | None:
        value = fields.get(name.casefold())
        if not isinstance(value, str) or not value.strip():
            return None
        return value.strip()

    version = text_value(context.version_field)
    iteration = text_value("System.IterationPath")
    matches = []
    matched_release_fields = []
    if context.iteration_path is not None:
        if iteration is not None:
            iteration_matches = (
                iteration.casefold() == context.iteration_path.casefold()
            )
            matches.append(iteration_matches)
            if iteration_matches:
                matched_release_fields.append("iteration_path")
    if context.target_version is not None and version is not None:
        version_matches = matches_target_version(
            version, context.target_version
        )
        matches.append(version_matches)
        if version_matches:
            matched_release_fields.append("target_version")
    requested_fields = sum(
        value is not None
        for value in (context.iteration_path, context.target_version)
    )
    if any(value is False for value in matches):
        match = False
    elif len(matches) == requested_fields:
        match = True
    else:
        match = None
    return {
        "target_version": version,
        "iteration_path": iteration,
        "matches_requested_scope": match,
        "matched_release_fields": matched_release_fields,
    }


def _scope_failure(
    record: dict[str, Any],
    context: WorkItemConfig | _SearchScope,
) -> str | None:
    failure = _project_area_failure(record, context)
    if failure is not None:
        return failure
    match = _release_metadata(record, context)["matches_requested_scope"]
    if match is None:
        return "missing_scope_fields"
    return None if match else "outside_scope"


def _description_snippet(value: Any, max_length: int = 240) -> str | None:
    """Extract a short, readable description.

    Args:
        value (Any): Raw description field.
        max_length (int, optional): Character limit. Defaults to 240.
    Returns:
        str | None: Normalized snippet, or None for missing text.
    """
    if not isinstance(value, str):
        return None
    text = " ".join(BeautifulSoup(value, "html.parser").stripped_strings)
    text = " ".join(text.split())
    if not text:
        return None
    if len(text) <= max_length:
        return text
    if max_length <= 3:
        return text[:max_length]
    return text[: max_length - 3].rstrip() + "..."
