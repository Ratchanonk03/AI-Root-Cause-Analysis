import logging

from pathlib import Path
from bs4 import BeautifulSoup

from .models.test_report import TestReport

logger = logging.getLogger(__name__)

class RanorexLogParser:
    # =============================== PUBLIC METHOD ==================================
    def _make_soup(self, file_path) -> None:
        xml_text = file_path.read_text(
            encoding="utf-8",
            errors="ignore"
        )

        return BeautifulSoup(xml_text, "lxml-xml")

    def parse_xml_report(self, in_path):
        path = in_path
        soup = self._make_soup(path)
        
        return TestReport.from_xml(path, soup)
    
    def from_json(self, path: Path | str):
        logger.debug(f"input path: {path}, type: {type(path)}")

        if isinstance(path, str):
            path = Path(path)

        if not path.exists():
            raise ValueError(f"Json file is not found at: {path}")
        
        json_paths = []
        if path.is_dir():
            json_paths = [
                p for p in path.rglob("*")
                if p.is_file() and p.suffix.lower() == ".json"
            ]
        elif path.is_file():
            json_paths = [path]

        logger.debug(f"Found: {len(json_paths)}")

        reports = []
        for json_path in json_paths:
                logger.debug(f"loading: {json_path}")
                report = TestReport.from_json(json_path)
                reports.append(report)

        return reports
