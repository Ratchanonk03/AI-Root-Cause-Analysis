from typing import Annotated, Literal, TypeAlias
from uuid import UUID, uuid5
import json

from pydantic import (
    AnyHttpUrl,
    BaseModel,
    ConfigDict,
    Field,
    field_validator,
    NonNegativeInt,
    NonNegativeInt,
)

from namespace import RCA_NAMESPACE


class AzureDevOpsWorkItemFieldSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_type: Literal["azure_dev_ops_work_item_field"] = Field(
        default="azure_dev_ops_work_item_field",
        description=(
            "Discriminator identifying this as an Azure DevOps work-item "
            "field source. Always use 'azure_dev_ops_work_item_field'."
        ),
    )

    organization_name: str = Field(
        description=("Name of the Azure DevOps organization containing the work item, ")
    )

    project_name: str = Field(
        description=("Name of the Azure DevOps project containing the work item, ")
    )

    work_item_id: NonNegativeInt = Field(
        description="Numeric ID of the Azure DevOps work item."
    )

    revision: NonNegativeInt = Field(
        description=(
            "Exact work-item revision from which the evidence was extracted. "
            "Use the value returned in the work item's 'rev' property."
        )
    )

    field_name: str = Field(
        description=(
            "Azure DevOps reference name of the field containing the evidence, "
            "for example 'System.Title' or 'System.Description'."
        )
    )

    def create_id(self) -> UUID:
        """Create a deterministic identifier for this evidence source."""

        components = {
            "source_type": self.source_type,
            "organization_name": self.organization_name.casefold(),
            "project_name": self.project_name.casefold(),
            "work_item_id": self.work_item_id,
            "revision": self.revision,
            "field_name": (
                self.field_name.casefold() if self.field_name is not None else None
            ),
        }

        canonical = json.dumps(
            components,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return uuid5(RCA_NAMESPACE, canonical)


class AzureDevOpsWorkItemCommentSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_type: Literal["azure_dev_ops_work_item_comment"] = Field(
        default="azure_dev_ops_work_item_comment",
        description=(
            "Discriminator identifying this as an Azure DevOps work-item "
            "comment source. Always use "
            "'azure_dev_ops_work_item_comment'."
        ),
    )

    organization_name: str = Field(
        description=(
            "Name of the Azure DevOps organization containing the " "work item."
        )
    )

    project_name: str = Field(
        description=("Name of the Azure DevOps project containing the work item.")
    )

    work_item_id: NonNegativeInt = Field(
        description=(
            "Numeric ID of the Azure DevOps work item containing the " "comment."
        )
    )

    comment_index: NonNegativeInt = Field(
        description=(
            "Zero-based index of the specific Azure DevOps comment from which "
            "the evidence was extracted. Use the value returned in the "
            "work item's 'comments' array."
        )
    )

    comment_id: NonNegativeInt = Field(
        description=(
            "Numeric ID of the specific Azure DevOps comment from which "
            "the evidence was extracted."
        )
    )

    comment_version: NonNegativeInt = Field(
        description=(
            "Exact comment version from which the evidence was extracted. "
            "Use the value returned in the comment's 'version' property."
        )
    )

    def create_id(self) -> UUID:
        """Create a deterministic identifier for this evidence source."""

        components = {
            "source_type": self.source_type,
            "organization_name": self.organization_name.casefold(),
            "project_name": self.project_name.casefold(),
            "work_item_id": self.work_item_id,
            "comment_id": self.comment_id,
            "comment_version": self.comment_version,
        }

        canonical = json.dumps(
            components,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return uuid5(RCA_NAMESPACE, canonical)


class AzureDevOpsWikiSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    source_type: Literal["azure_dev_ops_wiki"] = Field(
        default="azure_dev_ops_wiki",
        description=(
            "Discriminator identifyingalisme this as an Azure DevOps wiki-page "
            "source. Always use 'azure_dev_ops_wiki'."
        ),
    )

    organization_name: str = Field(
        description=("Name of the Azure DevOps organization containing the wiki.")
    )

    project_name: str = Field(
        description=("Name of the Azure DevOps project containing the wiki.")
    )

    wiki_identifier: str = Field(
        description=(
            "Unique name or ID of the Azure DevOps wiki, "
            "for example 'ShopDemo.wiki'."
        )
    )

    wiki_page_path: str | None = Field(
        description=(
            "Full path of the wiki page, beginning with '/', "
            "for example '/ShopDemo/v2.4.1'."
        )
    )

    page_id: NonNegativeInt | None = Field(
        description=("Numeric ID of the wiki page, when returned by Azure DevOps."),
    )

    @field_validator("wiki_page_path")
    @classmethod
    def normalize_page_path(cls, value: str | None) -> str | None:
        if value is None:
            return None

        path = value.strip()

        if not path.startswith("/"):
            path = f"/{path}"

        if len(path) > 1:
            path = path.rstrip("/")

        return path

    def create_id(self) -> UUID:
        """Create a deterministic identifier for this evidence source."""

        components = {
            "source_type": self.source_type,
            "organization_name": self.organization_name.casefold(),
            "project_name": self.project_name.casefold(),
            "wiki_identifier": self.wiki_identifier.casefold(),
            "wiki_page_path": self.wiki_page_path,
            "page_id": self.page_id,
        }

        canonical = json.dumps(
            components,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        return uuid5(RCA_NAMESPACE, canonical)


AzureDevOpsSource: TypeAlias = Annotated[
    AzureDevOpsWorkItemFieldSource
    | AzureDevOpsWorkItemCommentSource
    | AzureDevOpsWikiSource,
    Field(discriminator="source_type"),
]
