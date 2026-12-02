from data_models.evidence.sources.file_source import FileSource
from data_models.evidence.sources.log_source import LogSource
from data_models.evidence.sources.git_repo_source import GitRepoSource
from data_models.evidence.sources.azure_dev_ops_source import (
    AzureDevOpsWorkItemFieldSource,
    AzureDevOpsWorkItemCommentSource,
    AzureDevOpsWikiSource,
)

from pydantic import Field
from typing import TypeAlias, Annotated

AnySource: TypeAlias = Annotated[
    LogSource
    | FileSource
    | GitRepoSource
    | AzureDevOpsWorkItemFieldSource
    | AzureDevOpsWorkItemCommentSource
    | AzureDevOpsWikiSource,
    Field(discriminator="source_type"),
]
