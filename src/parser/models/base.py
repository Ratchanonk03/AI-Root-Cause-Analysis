import json

from pathlib import Path
from typing import Self
from bs4.element import Tag

from abc import ABC, abstractmethod
from .enums import Result


class BaseTestModel(ABC):
    @abstractmethod
    def to_dict(self) -> dict:
        pass

    @classmethod
    @abstractmethod
    def from_dict(cls, data: dict) -> Self:
        pass

    @classmethod
    def from_json(cls, json_path: Path | str):
        if isinstance(json_path, str):
            json_path = Path(json_path)

        if not json_path.exists():
            raise ValueError(f"Json file is not found at: {json_path}")

        with open(json_path, "r", encoding="utf-8") as f:
            data = json.load(f)

        return cls.from_dict(data)

    def to_json(self, indent=4):

        dict = self.to_dict()

        return json.dumps(obj=dict, indent=indent, ensure_ascii=True)


class BaseActivity(BaseTestModel):
    def __init__(self):
        self.run_id = ""
        self.result: Result | None = None
        self.duration_ms = None

    # ============================== PUBLIC METHOD =================================
    @classmethod
    def from_xml(cls, index: int, xml: Tag) -> Self:
        obj = cls()

        attributes = dict(xml.attrs)

        if not attributes:
            raise ValueError("Node does not contain any attributes")

        obj.run_id = str(attributes.get("rid", "")).strip()
        obj.result = obj._parse_result(attributes)
        obj.duration_ms = str(attributes.get("durationms", "")).strip()

        return obj

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        obj = cls()

        obj.run_id = data.get("run_id")

        result = data.get("result")
        obj.result = Result.from_string(result) if result else None

        obj.duration_ms = data.get("duration_ms")

        return obj

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "result": self.result.name if self.result else None,
            "duration_ms": self.duration_ms,
        }

    # ============================== PRIVATE METHOD =================================
    def _parse_result(self, attributes):
        result = attributes.get("result")

        if not result:
            return None

        try:
            return Result.from_string(result)
        except ValueError:
            raise ValueError(
                f"Got unexpected result: {result}, expected: success', 'failed', 'ignored', 'blocked'"
            )
