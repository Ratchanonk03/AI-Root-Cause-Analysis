import json
from uuid import UUID, uuid5

from pydantic import BaseModel, Field, computed_field

from namespace import RCA_NAMESPACE
from data_models.evidence.sources.any_source import AnySource
from data_models.evidence.evidence_type import EvidenceType


class EvidenceItem(BaseModel):
    source: AnySource = Field(
        description=(
            "The exact source of the evidence. Use the source type matching "
            "the tool and origin of the evidence. "
            "Use LogSource with `source_type='log'` for all evidence extracted "
            "from the parsed report, including log messages, stack traces, "
            "test-case/module metadata, timestamps, and repository-item metadata. "
            "Use FileSource with `source_type='file'` only for filesystem evidence, "
            "and preserve the original report path in `source.file_path`. "
            "Use GitRepoSource with `source_type='git_repo'` for repository "
            "metadata and code obtained from Git repositories. Preserve the "
            "verified repository URL, file path, commit SHA, and any branch, "
            "tag, or line range used for inspection in that source. "
            "Use the corresponding Azure DevOps source for work-item fields, "
            "comments, and wiki pages. Never invent source types or provenance."
        )
    )

    evidence_type: EvidenceType = Field(
        description=(
            "The kind of evidence represented by this item. "
            "Use `file` for a filesystem path or file reference, including paths "
            "found inside log messages. Use `file_content` only when a file was "
            "successfully read. Use `image_observation` only when `read_image` "
            "successfully inspected the image. A Ranorex repository XPath is not "
            "a filesystem path."
        )
    )

    content: str | None = Field(
        default=None,
        description=(
            "The evidence content, interpreted according to `evidence_type`: "
            "For `file`, return only the filename with its extension, such as "
            "`Average.svg`; never return the full or resolved path. Set this to "
            "null when the file is unavailable. "
            "For `image_observation`, return a concise and objective description "
            "of what is visibly present in the inspected image; do not return the "
            "image filename or path and do not infer a cause. "
            "For `file_content`, return only relevant content extracted from a "
            "successfully read file. "
            "For `log_message`, `stacktrace`, `metadata`, or `code_snippet`, "
            "return the exact quotation or a detailed factual observation from "
            "the source. Never include unsupported interpretations."
        ),
    )

    alias: str | None = Field(
        default=None,
        pattern=r"^E[1-9][0-9]*$",
        description=(
            "Readable evidence citation assigned by application code, "
            "such as E1. Unique within an investigation and stable "
            "after registration."
        ),
    )

    @computed_field
    @property
    def id(self) -> UUID:
        """Identify an observation by source, type, and exact content.

        Returns:
            UUID: Deterministic identity of this evidence observation.
        """
        identity = {
            "source_id": str(self.source.create_id()),
            "evidence_type": self.evidence_type,
            "content": self.content,
        }
        canonical = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return uuid5(RCA_NAMESPACE, f"evidence-item:{canonical}")
