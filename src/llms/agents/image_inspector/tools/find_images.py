"""Discover supported image files in the configured report directory."""

from pathlib import Path, PureWindowsPath
from typing import Any

from langchain.tools import ToolRuntime, tool

from llms.agents.image_inspector.schemas import ImageInspectorContext

SUPPORTED_IMAGE_SUFFIXES = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".png",
        ".webp",
    }
)
MAX_IMAGE_CANDIDATES = 200


@tool
def find_images(
    runtime: ToolRuntime[ImageInspectorContext],
) -> dict[str, Any]:
    """Find image candidates under the configured lookup directory.

    Args:
        runtime (ToolRuntime): Image inspection context.

    Returns:
        dict[str, Any]: Discovery status, image candidates, and limitations.
    """
    root = Path(runtime.context.lookup_path)

    try:
        if not root.is_dir():
            return {
                "status": "invalid_directory",
                "lookup_path": str(root),
                "reason": "The lookup path is not an accessible directory.",
                "images": [],
            }

        referenced_paths = {
            PureWindowsPath(item.file_path).as_posix().casefold()
            for item in runtime.context.image_references
        }
        errors = []
        images = []

        for directory, _, filenames in root.walk(on_error=errors.append):
            for filename in sorted(filenames):
                path = directory / filename
                if path.suffix.lower() not in SUPPORTED_IMAGE_SUFFIXES:
                    continue
                if not path.is_file():
                    continue

                relative_path = path.relative_to(root).as_posix()
                absolute_path = path.resolve()
                matches_reference = (
                    relative_path.casefold() in referenced_paths
                    or PureWindowsPath(str(absolute_path))
                    .as_posix()
                    .casefold()
                    in referenced_paths
                )
                images.append(
                    {
                        "file_path": relative_path,
                        "matches_report_reference": matches_reference,
                    }
                )

        images.sort(
            key=lambda item: (
                not item["matches_report_reference"],
                item["file_path"].casefold(),
            )
        )

        if errors:
            status = "partial" if images else "error"
        else:
            status = "success" if images else "not_found"

        return {
            "status": status,
            "lookup_path": str(root),
            "images": images[:MAX_IMAGE_CANDIDATES],
            "total_matches": len(images),
            "truncated": len(images) > MAX_IMAGE_CANDIDATES,
            "limitations": [str(error) for error in errors],
        }
    except OSError as error:
        return {
            "status": "error",
            "lookup_path": str(root),
            "reason": str(error),
            "images": [],
        }
