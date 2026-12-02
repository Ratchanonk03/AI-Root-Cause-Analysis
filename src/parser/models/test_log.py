import re

from uuid import uuid5, UUID
from bs4.element import Tag

from .enums import LogLevel
from .test_error import TestError
from .base import BaseTestModel

ERROR_ID_NAMESPACE = UUID("8c8c8d64-4a92-4f6f-b1b1-0e33fd04b9e2")


class TestLog(BaseTestModel):
    def __init__(self):
        super().__init__()

        self.type = "test-log"
        self.module_run_id = None
        self.index = None
        self.time_in_module = None
        self.level: LogLevel | None = None
        self.category = None
        self.message = None
        self.image = None
        self.meta = {}

    # ============================== PUBLIC METHOD =================================
    @classmethod
    def from_xml(cls, index: int, log_xml: Tag, module_run_id: str):
        obj = cls()

        obj._ensure_log_item(log_xml)

        attributes = dict(log_xml.attrs)

        obj.index = index
        obj.module_run_id = module_run_id
        obj.time_in_module = attributes.get("timeRelativeToTestModuleStartTime")
        obj.level = LogLevel.from_string(attributes.get("level"))  # type: ignore
        obj.category = attributes.get("category")
        obj.message = log_xml.get_text(strip=True)
        obj.image = attributes.get("errimg")
        obj.meta = obj._parse_metainfo(log_xml)

        return obj

    @classmethod
    def from_dict(cls, data: dict):
        testlog = cls()

        testlog.type = data.get("type", "test-log")
        testlog.module_run_id = data.get("module_run_id")
        testlog.index = data.get("index")
        testlog.time_in_module = data.get("time_in_module")

        level = data.get("level")
        testlog.level = LogLevel.from_string(level) if level else None

        testlog.category = data.get("category")
        testlog.message = data.get("message")
        testlog.image = data.get("image")

        testlog.meta = data.get("meta", {})

        return testlog

    def get_image(self):
        return self.image

    def to_dict(self):
        out = {
            "type": self.type,
            "module_run_id": self.module_run_id,
            "index": self.index,
            "time_in_module": self.time_in_module,
            "level": self.level.name if self.level else None,
            "category": self.category,
            "message": self.message,
            "image": self.image,
            "meta": self.meta,
        }

        return out

    # ============================== PRIVATE METHOD =================================
    def _hash_error_id(self) -> str:
        tag = "|".join(
            [
                str(self.module_run_id),
                str(self.index),
                str(self.time_in_module),
            ]
        )
        return str(uuid5(ERROR_ID_NAMESPACE, tag))

    def _ensure_log_item(self, log_xml: Tag):
        tag = log_xml.name
        if tag != "item":
            raise ValueError(f"Expected 'tag:item' got 'tag:{tag}'")

    def _parse_error(self, attributes):
        id = self._hash_error_id()
        error_image = attributes.get("errimg")
        metadata = attributes.get("metadata")
        return TestError.from_xml(
            id,
            # self.source.get("report_name"),
            # self.source.get("test_case_run_id"),
            self.module_run_id,
            self.index,
            self.message,
            error_image,
            metadata,
        )

    def _parse_metainfo(self, log_xml: Tag):
        metainfo = log_xml.find("metainfo", recursive=False)

        if metainfo is None:
            return {}

        meta = {}

        for key, value in metainfo.attrs.items():
            if key in {"loglvl", "itemindex"}:
                continue

            if key == "stacktrace":
                trace = {}
                for i, line in enumerate(value.splitlines()):  # type: ignore
                    trace[i] = line.strip()

                value = trace

                if len(trace) == 1:
                    new_trace = {}
                    for i, line in enumerate(
                        re.split(r"\s+(?=at\s)", list(trace.values())[0])
                    ):
                        new_trace[i] = line.strip()

                    value = new_trace

            meta[key] = value

        return meta
