import json
from base64 import b64encode
from pathlib import Path

from langchain.messages import HumanMessage, ToolMessage
from langchain.tools import ToolRuntime, tool
from langgraph.types import Command


@tool
def load_image(
    path: str,
    runtime: ToolRuntime,
) -> Command | ToolMessage:
    """Load a selected image for visual inspection.

    Args:
        path: An absolute path or a path relative to the lookup directory.
    """
    try:
        image_path = Path(path)
        if not image_path.is_absolute():
            image_path = Path(runtime.context.lookup_path) / image_path
        image_path = image_path.resolve()

        mime_type = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
        }.get(image_path.suffix.lower())
        if mime_type is None:
            raise ValueError(
                "Unsupported image format. Use PNG, JPG, JPEG, or WEBP."
            )
        image_bytes = image_path.read_bytes()
    except (OSError, ValueError) as exc:
        return ToolMessage(
            content=f"Could not load image: {exc}",
            tool_call_id=runtime.tool_call_id,
            name="load_image",
            status="error",
        )

    source = {
        "source_type": "file",
        "file_path": str(image_path),
        "is_available": True,
    }
    return Command(
        update={
            "messages": [
                ToolMessage(
                    content=json.dumps({"source": source}),
                    tool_call_id=runtime.tool_call_id,
                    name="load_image",
                ),
                HumanMessage(
                    content=[
                        {
                            "type": "text",
                            "text": json.dumps({"source": source}),
                        },
                        {
                            "type": "image",
                            "base64": b64encode(image_bytes).decode("ascii"),
                            "mime_type": mime_type,
                        },
                    ],
                    additional_kwargs={
                        "image_tool_call_id": runtime.tool_call_id,
                    },
                ),
            ],
        }
    )
