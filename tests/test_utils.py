from typing import Any, Literal
import json


def parse_single_text_result(
    result: Any, mode: Literal["json", "plain"]
) -> dict[str, Any] | str:
    assert isinstance(result, list)
    assert len(result) == 1

    content_block = result[0]
    assert content_block["type"] == "text"

    text = content_block["text"]
    assert isinstance(text, str)

    if mode == "plain":
        return text

    data = json.loads(text)
    assert isinstance(data, dict)

    return data
