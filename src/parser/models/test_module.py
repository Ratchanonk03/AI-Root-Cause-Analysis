import logging

from bs4.element import Tag
from typing import Literal

from .enums import LogLevel
from .test_log import TestLog
from .base import BaseActivity

logger = logging.getLogger(__name__)


class TestModule(BaseActivity):
    def __init__(self):
        super().__init__()

        self.type = "module"
        self.index = None
        self.id = ""
        self.name = None
        self.data = {}
        self.logs: list[TestLog] = []

    # =============================== PUBLIC METHOD ==================================
    @classmethod
    def from_xml(cls, index: int, xml: Tag):
        obj = super().from_xml(index, xml)
        obj._ensure_test_module(xml)

        attributes = dict(xml.attrs)

        obj.index = index
        obj.id = str(attributes.get("moduleid", "")).strip()
        obj.name = obj._parse_module_name(attributes)
        obj.data = obj._parse_varbindings(xml)
        obj.logs = obj._parse_logs(xml)

        return obj

    @classmethod
    def from_dict(cls, data: dict):
        testmodule = super().from_dict(data)

        testmodule.type = data.get("type", "module")
        testmodule.index = data.get("index", 0)
        testmodule.id = data.get("id")
        testmodule.name = data.get("name")
        testmodule.data = data.get("data", {})

        testmodule.logs = [
            TestLog.from_dict(log_data) for log_data in data.get("logs", [])
        ]

        return testmodule

    def get_logs(
        self,
        log_level: (
            Literal["all", "success", "info", "warn", "error"] | LogLevel
        ) = "all",
    ) -> list[TestLog]:
        log_level = LogLevel.handle_log_level(log_level)

        outs = []
        for log in self.logs:
            if not isinstance(log.level, LogLevel):
                logger.debug(
                    f"Expected log.level to be LogLevel, got: {type(log.level)}"
                )
                continue

            if log.level >= log_level:
                outs.append(log)

        return outs

    def get_log_by_index(self, log_index: int) -> TestLog | None:
        for log in self.logs:
            if log.index == log_index:
                return log
        return None

    def to_dict(
        self,
        log_level: (
            Literal["all", "success", "info", "warn", "error"] | LogLevel
        ) = "all",
    ):
        log_level = LogLevel.handle_log_level(log_level)
        base = super().to_dict()

        out = {
            "type": self.type,
            "index": self.index,
            "run_id": base.get("run_id"),
            "id": self.id,
            "name": self.name,
            "result": base.get("result"),
            "duration_ms": base.get("duration_ms"),
            "data": self.data,
            "logs": [log.to_dict() for log in self.get_logs(log_level)],
        }

        return out

    # =============================== PRIVATE METHOD ==================================
    def _parse_module_name(self, attributes):
        display_name = attributes.get("displayName", "").strip()
        container_name = attributes.get("modulename", "").strip()

        if display_name and container_name and display_name != container_name:
            logger.warning("displayName and modulename are different")

        return display_name

    def _ensure_test_module(self, module_xml: Tag):
        attributes: dict = dict(module_xml.attrs)
        activity_type = attributes.get("type", "").strip()

        if activity_type != "test-module":
            raise ValueError(f"Expecting 'type:test-module' got 'type:{activity_type}'")

    def _parse_varbindings(self, module_xml):
        varbindings = module_xml.find("varbindings", recursive=False)

        if varbindings is None:
            return {}

        data = {}

        for varbinding in varbindings.find_all("varbinding", recursive=False):
            key = varbinding.attrs.get("name", "").strip()
            value = varbinding.attrs.get("value", "").strip()

            if key:
                data[key] = value

        return data

    def _parse_logs(self, module_xml):
        logs = []

        for i, item in enumerate(module_xml.find_all("item", recursive=False)):
            log = TestLog.from_xml(i, item, self.run_id)
            logs.append(log)

        return logs
