import json
from typing import Literal
from uuid import UUID, uuid5

from pydantic import BaseModel, Field

from namespace import RCA_NAMESPACE


class GitRepoSource(BaseModel):
    source_type: Literal["git_repo"] = Field(
        default="git_repo",
        frozen=True,
        description="Evidence obtained from a Git repository.",
    )
    repository_url: str = Field(
        description="Repository URL verified from tool results.",
    )
    file_path: str | None = Field(
        default=None,
        description="Repository file path; null for repository-level metadata.",
    )
    commit_sha: str | None = Field(
        default=None,
        description="Full verified SHA of the inspected commit.",
    )
    branch: str | None = Field(
        default=None,
        description="Branch explicitly used for inspection, if any.",
    )
    tag: str | None = Field(
        default=None,
        description="Tag explicitly used for inspection, if any.",
    )
    line_start: int | None = Field(
        default=None,
        description="Verified first line of the excerpt; otherwise null.",
    )
    line_end: int | None = Field(
        default=None,
        description="Verified last line of the excerpt; otherwise null.",
    )

    def create_id(self) -> UUID:
        identity = {
            "repository_url": self.repository_url.rstrip("/"),
            "file_path": self.file_path,
            "commit_sha": self.commit_sha,
            "branch": None if self.commit_sha else self.branch,
            "tag": None if self.commit_sha else self.tag,
            "line_start": self.line_start,
            "line_end": self.line_end,
        }
        canonical = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return uuid5(RCA_NAMESPACE, f"source:git_repo:{canonical}")
