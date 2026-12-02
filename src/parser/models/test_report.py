import shutil
import logging

from pathlib import Path
from bs4 import BeautifulSoup
from typing import Literal, Sequence

from .enums import LogLevel, Result
from .test_case import TestCase
from .base import BaseTestModel

logger = logging.getLogger(__name__)


class TestReport(BaseTestModel):
    def __init__(self):
        self.type = "report"
        self.name: str = ""
        self.id: str = ""
        self.rx_version: str = ""
        self.os_version: str = ""
        self.user: str = ""
        self.screen_resolution: str = ""
        self.timestamp_iso: str = ""

        self.testcases: list[TestCase] = []

    # ============================== PUBLIC METHOD =================================
    @classmethod
    def from_xml(cls, file_path: Path | str, soup: BeautifulSoup):
        report = cls()

        attribute = soup.find("activity")

        if attribute is None:
            raise ValueError("No 'activity' tag found in the XML.")

        name = ""
        if isinstance(file_path, Path):
            if file_path.name.endswith(".rxlog"):
                name = file_path.name.removesuffix(".rxlog")
            elif file_path.name.endswith(".rxlog.data"):
                name = file_path.name.removesuffix(".rxlog.data")

        report.name = name
        report.id = str(attribute.get("rid", ""))
        report.rx_version = str(attribute.get("rxversion", ""))
        report.os_version = str(attribute.get("osversion", ""))
        report.user = str(attribute.get("user", ""))
        report.screen_resolution = str(attribute.get("screenresolution", ""))
        report.timestamp_iso = str(attribute.get("timestampiso", ""))
        report.testcases = report._parse_testcases(soup)

        return report

    @classmethod
    def from_dict(cls, data: dict):
        report = cls()

        report.type = data.get("type", "report")
        report.name = data.get("name", "")
        report.id = str(data.get("id", ""))
        report.rx_version = str(data.get("rx_version", ""))
        report.os_version = str(data.get("os_version", ""))
        report.user = str(data.get("user", ""))
        report.screen_resolution = str(data.get("screen_resolution", ""))
        report.timestamp_iso = str(data.get("timestamp_iso", ""))
        report.testcases = [
            TestCase.from_dict(testcase_data)
            for testcase_data in data.get("testcases", [])
        ]

        return report

    def to_dict(
        self,
        test_results: Sequence[Result | str] | Result | str | Literal["all"] = "all",
        module_results: Sequence[Result | str] | Result | str | Literal["all"] = "all",
        reset_index: bool = False,
        log_level: (
            LogLevel | Literal["all", "success", "info", "warn", "error"]
        ) = "all",
    ):
        test_results = Result.make_allow_results(test_results)
        module_results = Result.make_allow_results(module_results)
        log_level = LogLevel.handle_log_level(log_level)

        testcases = self.get_testcases(test_results)
        list_testcase_dict = []
        for i, testcase in enumerate(testcases):
            if reset_index:
                testcase.index = i
            list_testcase_dict.append(testcase.to_dict())

        out = {
            "type": self.type,
            "id": str(self.id),
            "name": str(self.name),
            "rx_version": str(self.rx_version),
            "os_version": str(self.os_version),
            "user": str(self.user),
            "screen_resolution": str(self.screen_resolution),
            "timestamp_iso": str(self.timestamp_iso),
            "testcases": list_testcase_dict,
        }

        return out

    def copy_ranorex_dir(self, src_dir: Path, dest_dir: Path, strict: bool = False):
        # ====================== .rxlog =====================================
        rxlog_name = (
            f"{self.name}.rxlog"  # ex: ".../ShopDemo_Test_20260105_090000.rxlog"
        )
        rxlog_matches = list(src_dir.rglob(rxlog_name))
        logger.debug(f".rxlog matches: {rxlog_matches}")

        if not rxlog_matches:
            raise FileNotFoundError(f"Could not find {rxlog_name} inside {src_dir}")

        # ====================== .rxlog.data =====================================
        rxlog_data_name = f"{self.name}.rxlog.data"  # ex: ".../ShopDemo_Test_20260105_090000.rxlog.data"
        rxlog_data_matches = list(src_dir.rglob(rxlog_data_name))
        logger.debug(f".rxlog.data matches: {rxlog_data_matches}")

        if not rxlog_data_matches:
            raise FileNotFoundError(
                f"Could not find {rxlog_data_matches} inside {src_dir}"
            )

        report_dir = dest_dir / self.name
        report_dir.mkdir(parents=True, exist_ok=True)

        css_name = "RanorexReport.css"
        png_name = "RanorexReport.png"
        xsl_name = "RanorexReport.xsl"

        css_path = next(src_dir.rglob(css_name))
        png_path = next(src_dir.rglob(png_name))
        xsl_path = next(src_dir.rglob(xsl_name))

        # ====================== copying =====================================
        for rxlog_path, rxlog_data_path in zip(rxlog_matches, rxlog_data_matches):
            shutil.copyfile(rxlog_path, report_dir / rxlog_name)
            shutil.copyfile(rxlog_data_path, report_dir / rxlog_data_name)

            shutil.copyfile(css_path, report_dir / css_name)
            shutil.copyfile(png_path, report_dir / png_name)
            shutil.copyfile(xsl_path, report_dir / xsl_name)

        # ====================== images =====================================
        ### Might make this better ###
        for testcase in self.testcases:
            for module in testcase.modules:
                for log in module.logs:
                    image = log.get_image()

                    if image:
                        img_path = Path(image)
                        img_dir = img_path.parent

                        thumb_path = img_dir / f"{img_path.stem}_thumb{img_path.suffix}"

                        src_img = src_dir / img_path
                        src_thumb = src_dir / thumb_path

                        logger.debug(f"image path: {src_img}")
                        logger.debug(f"thump path: {src_thumb}")

                        dst_img = report_dir / img_path
                        dst_thumb = report_dir / thumb_path

                        dst_img.parent.mkdir(parents=True, exist_ok=True)
                        dst_thumb.parent.mkdir(parents=True, exist_ok=True)

                        if src_img.exists():
                            dst_img.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(src_img, dst_img)
                        else:
                            if strict:
                                raise FileNotFoundError(
                                    f"Could not find {src_img.stem} at {src_img}"
                                )

                            logger.warning(
                                f"image is not found at: {src_img}, skipping..."
                            )

                        if src_thumb.exists():
                            dst_thumb.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copyfile(src_thumb, dst_thumb)
                        else:
                            if strict:
                                raise FileNotFoundError(
                                    f"Could not find {src_thumb.stem} at {src_thumb}"
                                )

                            logger.warning(
                                f"image thumb is not found at: {src_thumb}, skipping..."
                            )

        return report_dir

    def save_to(
        self,
        dest: Path,
        test_results: Sequence[Result | str] | Result | str | Literal["all"] = "all",
        reset_index: bool = False,
    ):

        with open(dest / f"{self.name}.json", "w", encoding="utf-8") as f:
            f.write(self.to_json())

    def get_testcases(
        self, allow_results: Sequence[Result | str] | Result | str | Literal["all"]
    ) -> list[TestCase]:
        allow_results = Result.make_allow_results(allow_results)

        outs = []
        for testcase in self.testcases:
            if testcase.result in allow_results:
                outs.append(testcase)

        return outs

    def get_testcase_by_name(self, name: str) -> TestCase | None:
        for testcase in self.testcases:
            if testcase.name == name:
                return testcase

        return None

    def get_testcase_by_id(self, id: str) -> TestCase | None:
        for testcase in self.testcases:
            if testcase.id == id:
                return testcase

        return None

    def get_testcase_by_run_id(self, run_id: str) -> TestCase | None:
        for testcase in self.testcases:
            if testcase.run_id == run_id:
                return testcase

        return None

    def get_testcase_by_index(self, index: int) -> TestCase | None:
        for testcase in self.testcases:
            if testcase.index == index:
                return testcase

        return None

    # =============================== PRIVATE METHOD ==================================
    def _parse_testcases(self, soup):
        testcases = []

        for i, testcase_xml in enumerate(
            soup.find_all("activity", {"type": "test-case"})
        ):
            testcase = TestCase.from_xml(i, testcase_xml)
            testcases.append(testcase)

        return testcases
