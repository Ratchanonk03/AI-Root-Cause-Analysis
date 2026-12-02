from copy import deepcopy
from typing import Any

from pydantic import BaseModel


class AzureAdapter:
    """Adapter for Azure OpenAI provider"""

    def __init__(self) -> None:
        self.provider = "azure"

    def adapt_schema(self, schema: dict[str, Any] | type[BaseModel]) -> dict[str, Any]:
        """Return an adapted copy, preserving the original schema."""
        if isinstance(schema, type) and issubclass(schema, BaseModel):
            schema = schema.model_json_schema()

        adapted = deepcopy(schema)
        pending: list[Any] = [adapted]

        while pending:
            node = pending.pop()

            if isinstance(node, dict):
                if "oneOf" in node:
                    discriminator = node.get("discriminator", {})
                    mapping = discriminator.get("mapping", {})
                    refs = [variant.get("$ref") for variant in node["oneOf"]]
                    if (
                        not discriminator.get("propertyName")
                        or not mapping
                        or None in refs
                        or len(set(refs)) != len(refs)
                        or set(refs) != set(mapping.values())
                        or "anyOf" in node
                    ):
                        raise ValueError("Cannot safely adapt this oneOf schema")

                    node["anyOf"] = node.pop("oneOf")
                    node.pop("discriminator")

                pending.extend(node.values())

            elif isinstance(node, list):
                pending.extend(node)

        return adapted
