import json
from typing import Literal
from uuid import UUID, uuid5
from pathlib import PureWindowsPath

from pydantic import BaseModel, Field

from namespace import RCA_NAMESPACE


class FileSource(BaseModel):
    source_type: Literal["file"] = Field(
        frozen=True,
        description="Identifies this source as a filesystem file reference.",
    )

    file_path: str = Field(
        description=(
            "The original filesystem path referenced by the report or log. "
            "Store the path here, never in EvidenceItem.content. This may be "
            "relative or absolute."
        )
    )

    is_available: bool = Field(
        description=(
            "Whether file resolution successfully located the referenced file. "
            "Set to true only after the referenced file has been verified to exist "
            "or the image inspector successfully loads it; otherwise set to false."
        ),
    )

    def create_id(self) -> UUID:
        if not self.file_path:
            raise ValueError("Cannot create a FileSource ID without file_path")

        identity = {  # Might need to add more fields to the identity if necessary
            "source_type": self.source_type,
            "file_path": self._normalize_path(self.file_path),
        }

        canonical = json.dumps(
            identity,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )

        identity = f"source:{self.source_type}:{canonical}"
        return uuid5(RCA_NAMESPACE, identity)

    @staticmethod
    def _normalize_path(path: str) -> str:
        return PureWindowsPath(path.strip()).as_posix().lower()
