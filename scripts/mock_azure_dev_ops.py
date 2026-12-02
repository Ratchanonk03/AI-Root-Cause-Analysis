"""Serve Azure DevOps work items and repository files from local mock data.

`MockAzureDevOpsMCP` mirrors the parts of `AzureDevOpsMCP` used by the
investigation: work-item snapshots and records for `AzureDevOpsResources`,
and read-only code tools for the code inspector. `mock_azure_dev_ops()`
patches `graphs.runner.AzureDevOpsMCP` so no MCP server is started.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Self
from unittest.mock import patch
from uuid import uuid4

from langchain_core.runnables import RunnableConfig
from langchain_core.tools import BaseTool, StructuredTool, ToolException
from pydantic import BaseModel, Field

from resources.azure_dev_ops.mcp import TOOLSET_TOOLS
from resources.azure_dev_ops.schema import WorkItemSnapshot
from resources.azure_dev_ops.utils import _make_search_scope, _scope_failure

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOCK_DATA = PROJECT_ROOT / "mock" / "azure_dev_ops"
logger = logging.getLogger(__name__)


def _wrap(payload: Any) -> str:
    """Enclose a payload in MCP untrusted-content delimiters.

    Args:
        payload (Any): Text or JSON-serializable value.
    Returns:
        str: Delimited response text.
    """
    nonce = uuid4().hex
    body = payload if isinstance(payload, str) else json.dumps(payload, indent=2)
    return f"<<{nonce}>> untrusted content <<{nonce}>>\n{body}\n<</{nonce}>>"


# =============================== TOOL SCHEMAS ===================================
class SearchCodeArgs(BaseModel):
    """Arguments for mock code search."""

    searchText: str = Field(description="Text to search for in repository files.")
    project: str | list[str] | None = Field(default=None, description="Project filter.")
    repository: list[str] | None = Field(default=None, description="Repository names.")
    path: list[str] | None = Field(default=None, description="Path prefixes.")
    branch: list[str] | None = Field(default=None, description="Branch names.")
    top: int = Field(default=5, description="Maximum results to return.")
    skip: int = Field(default=0, description="Results to skip.")
    includeFacets: bool = Field(default=False, description="Ignored by the mock.")


class RepoFileArgs(BaseModel):
    """Arguments for mock file reads."""

    action: Literal["get_content", "list_directory"] = Field(description="Read a file or list a directory.")
    repositoryId: str = Field(description="Repository name or ID.")
    path: str = Field(default="/", description="File or directory path.")
    project: str | None = Field(default=None, description="Project containing the repository.")
    version: str | None = Field(default=None, description="Branch name or commit SHA.")
    versionType: Literal["branch", "commit", "tag"] | None = Field(default=None, description="Kind of version.")
    recursive: bool = Field(default=False, description="List subdirectories recursively.")


class RepoRepositoryArgs(BaseModel):
    """Arguments for mock repository lookup."""

    action: Literal["get", "list"] = Field(description="Get one repository or list all.")
    project: str | None = Field(default=None, description="Project filter.")
    repositoryId: str | None = Field(default=None, description="Repository name or ID for get.")


class RepoBranchArgs(BaseModel):
    """Arguments for mock branch lookup."""

    action: Literal["get", "list", "list_mine"] = Field(description="Get one branch or list branches.")
    repositoryId: str = Field(description="Repository name or ID.")
    project: str | None = Field(default=None, description="Project containing the repository.")
    branchName: str | None = Field(default=None, description="Branch name for get.")


class CoreListProjectsArgs(BaseModel):
    """Arguments for mock project listing."""


# ============================== MOCK ADAPTER ====================================
class MockAzureDevOpsMCP:
    """Duck-typed stand-in for `AzureDevOpsMCP` backed by local files."""

    def __init__(self, data_dir: Path, *, organization: str) -> None:
        """Load mock work items and locate the mock repository.

        Args:
            data_dir (Path): Directory with work_items.json and repository/.
            organization (str): Organization requested by the application.
        Raises:
            OSError: The mock data cannot be read.
            ValueError: The mock data is invalid.
        """
        data = json.loads((data_dir / "work_items.json").read_text(encoding="utf-8"))
        if not isinstance(data, dict) or not isinstance(data.get("work_items"), list):
            raise ValueError(f"Invalid mock work-item file in {data_dir}")
        if organization.casefold() != str(data.get("organization", "")).casefold():
            logger.warning(
                "Mock data organization %r differs from requested %r.",
                data.get("organization"),
                organization,
            )
        self.organization = organization
        self._project = str(data["project"])
        self._repository = dict(data["repository"])
        self._work_items = {int(item["id"]): item for item in data["work_items"]}
        self._repo_root = (data_dir / "repository").resolve()
        if not self._repo_root.is_dir():
            raise ValueError(f"Mock repository directory missing: {self._repo_root}")

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *exc_info: object) -> None:
        return None

    # ----------------------------- work items -----------------------------------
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
        """Return IDs of mock work items inside the requested scope.

        Args:
            project (str): Required project.
            area_path (str): Required area prefix.
            target_version (str | None, optional): Version filter.
                Defaults to None.
            iteration_path (str | None, optional): Iteration filter.
                Defaults to None.
            version_field (str, optional): Version field reference.
                Defaults to "Custom.TargetVersion".
            config (RunnableConfig | None, optional): Unused.
                Defaults to None.
        Returns:
            WorkItemSnapshot: Complete snapshot of matching IDs.
        Raises:
            ValueError: Scope values are invalid.
        """
        scope = _make_search_scope(
            project, area_path, target_version, iteration_path, version_field
        )
        ids = sorted(
            item_id
            for item_id, item in self._work_items.items()
            if _scope_failure(item, scope) is None
        )
        return WorkItemSnapshot(
            snapshot_id=str(uuid4()),
            as_of=datetime.now(timezone.utc).isoformat(),
            work_item_ids=ids,
            complete=True,
        )

    async def fetch_work_item_records(
        self,
        project: str,
        work_item_ids: list[int],
        *,
        fields: list[str],
        config: RunnableConfig | None = None,
    ) -> list[dict[str, Any]]:
        """Return requested fields of mock work items.

        Args:
            project (str): Project containing the records.
            work_item_ids (list[int]): Positive work-item IDs.
            fields (list[str]): Field reference names to return.
            config (RunnableConfig | None, optional): Unused.
                Defaults to None.
        Returns:
            list[dict[str, Any]]: Records in requested order; unknown IDs
                and other projects are omitted.
        Raises:
            ValueError: IDs or fields are invalid.
        """
        if any(type(value) is not int or value <= 0 for value in work_item_ids):
            raise ValueError("Work-item IDs must be positive integers.")
        if not fields or any(not isinstance(value, str) or not value for value in fields):
            raise ValueError("Field names must be nonblank strings.")
        records = []
        for item_id in dict.fromkeys(work_item_ids):
            item = self._work_items.get(item_id)
            if item is None or item["fields"].get("System.TeamProject", "").casefold() != project.casefold():
                continue
            records.append(
                {
                    "id": item_id,
                    "rev": item["rev"],
                    "url": f"https://dev.azure.example/{self.organization}/{project}/_workitems/edit/{item_id}",
                    "fields": {
                        name: item["fields"][name]
                        for name in fields
                        if name in item["fields"]
                    },
                }
            )
        return records

    # ------------------------------ code tools ----------------------------------
    async def list_tools(
        self,
        *,
        toolsets: Sequence[str] | Literal["all"] = ("core",),
        read_only: bool = False,
        cache_mode: str = "use",
    ) -> list[BaseTool]:
        """Return mock read-only tools for the selected toolsets.

        Args:
            toolsets (Sequence[str] | Literal["all"], optional): Toolsets to
                include. Defaults to core only.
            read_only (bool, optional): Accepted for compatibility; every
                mock tool is read-only. Defaults to False.
            cache_mode (str, optional): Ignored. Defaults to "use".
        Returns:
            list[BaseTool]: Selected mock tools.
        """
        tools = [
            self._tool("search_code", "Search repository code using searchText.", SearchCodeArgs, self._search_code),
            self._tool("repo_file", "Read a file (get_content) or list a directory (list_directory).", RepoFileArgs, self._repo_file),
            self._tool("repo_repository", "Get or list repositories.", RepoRepositoryArgs, self._repo_repository),
            self._tool("repo_branch", "Get or list repository branches.", RepoBranchArgs, self._repo_branch),
            self._tool("core_list_projects", "List projects in the organization.", CoreListProjectsArgs, self._core_list_projects),
        ]
        if toolsets == "all":
            return tools
        names = {name for toolset in toolsets for name in TOOLSET_TOOLS.get(toolset, ())}
        return [tool for tool in tools if tool.name in names]

    @staticmethod
    def _tool(name: str, description: str, schema: type[BaseModel], coroutine: Any) -> StructuredTool:
        return StructuredTool.from_function(
            coroutine=coroutine,
            name=name,
            description=description,
            args_schema=schema,
            handle_tool_error=True,
        )

    def _repository_info(self) -> dict[str, Any]:
        return {
            "id": self._repository["id"],
            "name": self._repository["name"],
            "project": {"name": self._project},
            "defaultBranch": f"refs/heads/{self._repository['default_branch']}",
            "remoteUrl": f"https://dev.azure.example/{self.organization}/{self._project}/_git/{self._repository['name']}",
        }

    def _check_repository(self, repository_id: str | None) -> None:
        if repository_id is None:
            return
        name = repository_id.rstrip("/").rsplit("/", 1)[-1]
        if name.casefold() not in {
            str(self._repository["name"]).casefold(),
            str(self._repository["id"]).casefold(),
        }:
            raise ToolException(f"Repository {repository_id!r} was not found.")

    def _check_version(self, version: str | None, version_type: str | None) -> None:
        if version is None:
            return
        allowed = {self._repository["default_branch"].casefold(), str(self._repository["commit"]).casefold()}
        if version.removeprefix("refs/heads/").casefold() not in allowed:
            raise ToolException(f"Version {version!r} ({version_type or 'branch'}) was not found.")

    def _resolve(self, path: str) -> Path:
        relative = path.replace("\\", "/").strip("/")
        target = (self._repo_root / relative).resolve()
        if not target.is_relative_to(self._repo_root):
            raise ToolException(f"Path {path!r} is outside the repository.")
        return target

    def _files(self) -> list[Path]:
        return sorted(path for path in self._repo_root.rglob("*") if path.is_file())

    def _repo_path(self, path: Path) -> str:
        return "/" + path.relative_to(self._repo_root).as_posix()

    async def _search_code(
        self,
        searchText: str,
        project: str | list[str] | None = None,
        repository: list[str] | None = None,
        path: list[str] | None = None,
        branch: list[str] | None = None,
        top: int = 5,
        skip: int = 0,
        includeFacets: bool = False,
    ) -> str:
        projects = [project] if isinstance(project, str) else project
        if projects and self._project.casefold() not in {p.casefold() for p in projects}:
            return _wrap({"count": 0, "results": []})
        if repository:
            try:
                for name in repository:
                    self._check_repository(name)
            except ToolException:
                return _wrap({"count": 0, "results": []})
        if branch and self._repository["default_branch"].casefold() not in {b.casefold() for b in branch}:
            return _wrap({"count": 0, "results": []})

        terms = [term.strip("\"'").casefold() for term in searchText.split() if term.strip("\"'")]
        prefixes = ["/" + p.replace("\\", "/").strip("/") for p in path or []]
        results = []
        for file in self._files():
            repo_path = self._repo_path(file)
            if prefixes and not any(repo_path.casefold().startswith(p.casefold()) for p in prefixes):
                continue
            text = file.read_text(encoding="utf-8")
            haystack = (repo_path + "\n" + text).casefold()
            if not terms or not all(term in haystack for term in terms):
                continue
            lines = [
                {"line": number, "text": line.strip()}
                for number, line in enumerate(text.splitlines(), start=1)
                if any(term in line.casefold() for term in terms)
            ]
            results.append(
                {
                    "fileName": file.name,
                    "path": repo_path,
                    "project": {"name": self._project},
                    "repository": {"name": self._repository["name"], "id": self._repository["id"]},
                    "versions": [
                        {"branchName": self._repository["default_branch"], "changeId": self._repository["commit"]}
                    ],
                    "matches": {"content": lines[:10]},
                }
            )
        page = results[skip : skip + top]
        return _wrap({"count": len(results), "results": page})

    async def _repo_file(
        self,
        action: str,
        repositoryId: str,
        path: str = "/",
        project: str | None = None,
        version: str | None = None,
        versionType: str | None = None,
        recursive: bool = False,
    ) -> str:
        self._check_repository(repositoryId)
        self._check_version(version, versionType)
        target = self._resolve(path)
        if action == "get_content":
            if not target.is_file():
                raise ToolException(f"File {path!r} was not found.")
            return _wrap(target.read_text(encoding="utf-8"))
        if not target.is_dir():
            raise ToolException(f"Directory {path!r} was not found.")
        children = target.rglob("*") if recursive else target.iterdir()
        entries = [
            {"path": self._repo_path(child), "isFolder": child.is_dir()}
            for child in sorted(children)
        ]
        return _wrap({"count": len(entries), "value": entries})

    async def _repo_repository(
        self,
        action: str,
        project: str | None = None,
        repositoryId: str | None = None,
    ) -> str:
        if project and project.casefold() != self._project.casefold():
            return _wrap([] if action == "list" else {})
        if action == "list":
            return _wrap([self._repository_info()])
        self._check_repository(repositoryId)
        return _wrap(self._repository_info())

    async def _repo_branch(
        self,
        action: str,
        repositoryId: str,
        project: str | None = None,
        branchName: str | None = None,
    ) -> str:
        self._check_repository(repositoryId)
        branch = {
            "name": f"refs/heads/{self._repository['default_branch']}",
            "objectId": self._repository["commit"],
        }
        if action == "get":
            self._check_version(branchName, "branch")
            return _wrap(branch)
        return _wrap([branch])

    async def _core_list_projects(self) -> str:
        return _wrap([{"name": self._project, "state": "wellFormed"}])


@contextmanager
def mock_azure_dev_ops(data_dir: Path = DEFAULT_MOCK_DATA) -> Iterator[None]:
    """Patch the investigation runner to use mock Azure DevOps data.

    Args:
        data_dir (Path, optional): Directory with work_items.json and
            repository/. Defaults to mock/azure_dev_ops.
    Yields:
        None: While `graphs.runner.AzureDevOpsMCP` is replaced.
    """

    def make_mock(*, organization: str, **_: object) -> MockAzureDevOpsMCP:
        return MockAzureDevOpsMCP(data_dir, organization=organization)

    with patch("graphs.runner.AzureDevOpsMCP", side_effect=make_mock):
        yield
