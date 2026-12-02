"""Build real resource contexts around offline Azure DevOps adapters."""

from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

from config import WorkItemConfig
from llms.agents.azure_dev_ops_inspector.schema import (
    AzureDevOpsInspectorContext,
)
from resources.azure_dev_ops.resource import AzureDevOpsResources
from resources.azure_dev_ops.schema import WorkItemSnapshot


def make_context(
    organization="org",
    project="project",
    **settings,
) -> AzureDevOpsInspectorContext:
    """Construct a resource-backed context without external I/O.

    Args:
        organization (str, optional): Organization. Defaults to "org".
        project (str, optional): Project. Defaults to "project".
        **settings (Any): Remaining independently validated scope fields.
    Returns:
        AzureDevOpsInspectorContext: Real context and cached-resource adapter.
    """
    settings.pop("app_name", None)
    scope = WorkItemConfig(
        organization=organization,
        project=project,
        **settings,
    )
    adapter = MagicMock()
    adapter.snapshot_work_item_ids = AsyncMock(
        return_value=WorkItemSnapshot(
            snapshot_id=str(uuid4()),
            as_of="2026-11-18T00:00:00+00:00",
            work_item_ids=[123],
            complete=True,
        )
    )

    async def records(project, ids, *, fields, config=None):
        """Return requested offline records with exact scope and revisions.

        Args:
            project (str): Requested project.
            ids (list[int]): Requested IDs.
            fields (list[str]): Requested field reference names.
            config (Any, optional): Invocation settings. Defaults to None.
        Returns:
            list[dict]: Scoped work-item records.
        """
        values = {
            "System.TeamProject": scope.project,
            "System.AreaPath": scope.area_path,
            "System.Title": "Mapping behavior",
            "System.WorkItemType": "Bug",
            "System.Description": "Expected mapping behavior",
        }
        if scope.target_version is not None:
            values[scope.version_field] = scope.target_version.replace(".x", ".1")
        if scope.iteration_path is not None:
            values["System.IterationPath"] = scope.iteration_path
        return [
            {
                "id": item_id,
                "rev": 2,
                "fields": {
                    key: value for key, value in values.items() if key in fields
                },
            }
            for item_id in ids
        ]

    adapter.fetch_work_item_records = AsyncMock(side_effect=records)
    return AzureDevOpsInspectorContext(
        resource=AzureDevOpsResources(
            azure_dev_ops_mcp=adapter,
            scope=scope,
        )
    )


def make_application(context_key="app", **settings):
    """Build an immutable offline application snapshot.

    Args:
        context_key (str, optional): Application selector. Defaults to "app".
        **settings (Any): Work-item settings and optional repository settings.
    Returns:
        ApplicationConfig: Validated application configuration.
    """
    from config import ApplicationConfig, RepositoryConfig

    repository = settings.pop("repository", None)
    app_name = settings.pop("app_name", "Application")
    values = {
        "organization": "org",
        "project": "project",
        "area_path": "project/app",
        "target_version": "6.1.x",
        **settings,
    }
    return ApplicationConfig(
        context_key=context_key,
        app_name=app_name,
        work_items=WorkItemConfig(**values),
        repository=(
            RepositoryConfig.model_validate(repository)
            if repository is not None
            else None
        ),
    )
