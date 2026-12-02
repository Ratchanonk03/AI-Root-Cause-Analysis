import logging

from bs4.element import Tag
from typing import Literal, Sequence

from .enums import LogLevel, Result
from .test_module import TestModule
from .base import BaseActivity

logger = logging.getLogger(__name__)


class TestCase(BaseActivity):
    def __init__(self):
        super().__init__()

        self.type = "test-case"
        self.index = 0
        self.id = ""
        self.name = ""
        self.data = {}
        self.modules: list[TestModule] = []

    # =============================== PUBLIC METHOD ==================================
    @classmethod
    def from_xml(cls, index: int, xml: Tag):
        obj = super().from_xml(index, xml)
        obj._ensure_test_case(xml)

        attributes = dict(xml.attrs)

        obj.index = index
        obj.id = str(attributes.get("testcontainerid", "")).strip()
        obj.name = obj._parse_case_name(attributes)
        obj.data = obj._parse_datarow(xml)
        obj.modules = obj._parse_modules(xml)

        return obj

    @classmethod
    def from_dict(cls, data: dict):
        testcase = super().from_dict(data)

        testcase.type = data.get("type", "test-case")
        testcase.index = data.get("index")
        testcase.id = data.get("id")
        testcase.name = data.get("name")
        testcase.data = data.get("data", {})

        testcase.modules = [
            TestModule.from_dict(module_data) for module_data in data.get("modules", [])
        ]

        return testcase

    def get_modules(
        self,
        allow_results: Sequence[Result | str] | Result | str | Literal["all"] = "all",
    ) -> list[TestModule]:
        allow_results = Result.make_allow_results(allow_results)

        outs = []
        for module in self.modules:
            if module.result in allow_results:
                outs.append(module)

        return outs

    def get_module_by_id(self, module_id: str) -> TestModule | None:
        for module in self.modules:
            if module.id == module_id:
                return module
        return None

    def get_module_by_run_id(self, module_run_id: str) -> TestModule | None:
        for module in self.modules:
            if module.run_id == module_run_id:
                return module
        return None

    def to_dict(
        self,
        modules_result: Sequence[Result | str] | Result | str | Literal["all"] = "all",
        log_level: (
            Literal["all", "success", "info", "warn", "error"] | LogLevel
        ) = "all",
    ):
        modules_result = Result.make_allow_results(modules_result)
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
            "modules": [
                module.to_dict(log_level) for module in self.get_modules(modules_result)
            ],
        }

        return out

    # =============================== PRIVATE METHOD ==================================
    def _parse_case_name(self, attributes):
        display_name = attributes.get("displayName", "").strip()
        header_text = attributes.get("headertext", "").strip()
        container_name = attributes.get("testcontainername", "").strip()

        if display_name and header_text and display_name != header_text:
            logger.warning("displayName and headertext are different")

        if display_name and container_name and display_name != container_name:
            logger.warning("displayName and testcontainername are different")

        return display_name

    def _ensure_test_case(self, testcase_xml: Tag):
        attributes: dict = dict(testcase_xml.attrs)
        activity_type = attributes.get("type")

        if activity_type != "test-case":
            raise ValueError(f"Expecting 'type:test-case' got 'type:{activity_type}'")

    def _parse_datarow(self, testcase_xml):
        datarow = testcase_xml.find("datarow", recursive=False)

        if datarow is None:
            return {}

        data = {}
        for field in datarow.find_all("field", recursive=False):
            key = field.get("name", "").strip()
            value = field.get_text(strip=True).strip()

            if key:
                data[key] = value

        return data

    def _parse_modules(self, testcase_xml):
        out = []
        for i, module_xml in enumerate(
            testcase_xml.find_all("activity", {"type": "test-module"})
        ):
            module = TestModule.from_xml(i, module_xml)
            out.append(module)

        return out
