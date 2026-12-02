"""Response wrappers for Azure DevOps MCP tools."""

import json
from functools import wraps
from typing import Any

from langchain_core.tools import BaseTool, StructuredTool

from resources.azure_dev_ops.utils import (
    _get_content_bounds as get_mcp_content_bounds,
)
from resources.azure_dev_ops.utils import (
    _get_response_text as get_mcp_response_text,
)


class CodeSearchWrapper:
    """Trim code-search results and preserve MCP content boundaries."""

    def __call__(
        self,
        tool: BaseTool,
    ) -> BaseTool:
        """Copy a code-search tool and wrap its async response.

        Args:
            tool (BaseTool): The search_code tool to wrap.

        Raises:
            TypeError: If the tool is not a StructuredTool.
            ValueError: If the tool is not search_code or has no
                coroutine.

        Returns:
            BaseTool: A copied tool with metadata-only search results.
        """
        if not isinstance(tool, StructuredTool):
            raise TypeError("CodeSearchWrapper requires a StructuredTool")
        if tool.name != "search_code":
            raise ValueError("CodeSearchWrapper only supports search_code")
        original = tool.coroutine
        if original is None:
            raise ValueError("search_code has no async implementation")
        response_format = tool.response_format

        @wraps(original)
        async def filtered_search(*args: Any, **kwargs: Any) -> Any:
            """Execute code search and trim the returned content.

            Args:
                *args (Any): Positional arguments for the original tool.
                **kwargs (Any): Named arguments for the original tool.

            Raises:
                ValueError: If the search response cannot be parsed.

            Returns:
                Any: Trimmed content and the original artifact when
                    present.
            """
            response = await original(*args, **kwargs)
            if response_format == "content_and_artifact":
                content, artifact = response
                return self.extract_metadata(content), artifact
            return self.extract_metadata(response)

        return tool.model_copy(update={"coroutine": filtered_search})

    @classmethod
    def extract_metadata(cls, response: Any) -> str:
        """Extract file metadata and preserve MCP content delimiters.

        Args:
            response (Any): Content returned by the code-search tool.

        Raises:
            ValueError: If content, delimiters, or metadata are invalid.

        Returns:
            str: File metadata enclosed by the original MCP delimiters.
        """
        text = cls._get_response_text(response)
        header_end, closing_start = cls._get_content_bounds(text)

        body = text[header_end:closing_start].lstrip()
        metadata, _ = json.JSONDecoder().raw_decode(body)

        if not isinstance(metadata, dict):
            raise ValueError("Search metadata is missing")

        search_results = metadata.get("results")
        if not isinstance(search_results, list):
            raise ValueError("Search metadata is missing")

        results = [cls._extract_result(item) for item in search_results]
        content = json.dumps(
            {"results": results},
            ensure_ascii=False,
            separators=(",", ":"),
        )

        return "\n".join((text[:header_end], content, text[closing_start:]))

    @staticmethod
    def _get_response_text(response: Any) -> str:
        """Normalize a tool response into text.

        Args:
            response (Any): Text, content blocks, or a tool message.

        Raises:
            ValueError: If the response cannot be normalized into text.

        Returns:
            str: Text content extracted from the response.
        """
        return get_mcp_response_text(response)

    @staticmethod
    def _get_content_bounds(text: str) -> tuple[int, int]:
        """Locate the metadata within MCP content delimiters.

        Args:
            text (str): Response text containing MCP content delimiters.

        Raises:
            ValueError: If the header or closing delimiter is invalid.

        Returns:
            tuple[int, int]: End of the header and start of the closing
                delimiter.
        """
        return get_mcp_content_bounds(text)

    @staticmethod
    def _extract_result(item: Any) -> dict[str, Any]:
        """Extract the identifying metadata from one search result.

        Args:
            item (Any): A result from the code-search response.

        Raises:
            ValueError: If the result or its nested metadata is invalid.

        Returns:
            dict[str, Any]: Project, repository, path, and commit
                metadata.
        """
        if not isinstance(item, dict):
            raise ValueError("Invalid search result")

        project = item.get("project") or {}
        repository = item.get("repository") or {}
        versions = item.get("versions") or [{}]

        if (
            not isinstance(project, dict)
            or not isinstance(repository, dict)
            or not isinstance(versions, list)
            or not isinstance(versions[0], dict)
        ):
            raise ValueError("Invalid search result metadata")

        return {
            "project": project.get("name"),
            "repository": repository.get("name"),
            "repository_id": repository.get("id"),
            "path": item.get("path"),
            "commit": versions[0].get("changeId"),
        }
