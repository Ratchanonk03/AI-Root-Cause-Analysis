"""Verify report-linked image selection and filesystem discovery."""

import json
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from data_models.evidence.evidence_item import EvidenceItem
from data_models.evidence.sources.file_source import FileSource
from llms.agents.image_inspector.agent import ImageInspectorAgent
from llms.agents.image_inspector.image_references import (
    get_testcase_image_references,
)
from llms.agents.image_inspector.schemas import ReportImageReference
from llms.agents.image_inspector.tools.find_images import (
    MAX_IMAGE_CANDIDATES,
    find_images,
)
from llms.agents.image_inspector.tools.load_image import load_image
from llms.contracts import EvidenceRequest, InspectorInput
from parser.models.test_case import TestCase as CaseModel


@pytest.fixture
def testcase():
    """Provide image references in failed and successful modules.

    Returns:
        CaseModel: Testcase containing references with distinct provenance.
    """
    return CaseModel.from_dict(
        {
            "name": "Case",
            "id": "case-id",
            "run_id": "case-run",
            "result": "FAILED",
            "modules": [
                {
                    "name": "Other",
                    "run_id": "other",
                    "result": "SUCCESS",
                    "logs": [
                        {
                            "index": 0,
                            "level": "ERROR",
                            "image": "other.png",
                        }
                    ],
                },
                {
                    "name": "Failed",
                    "run_id": "failed",
                    "result": "FAILED",
                    "logs": [
                        {
                            "index": 12,
                            "level": "SUCCESS",
                            "image": "before.png",
                        },
                        {
                            "index": 13,
                            "level": "FAILURE",
                            "image": "images/failure.JPG",
                        },
                        {
                            "index": 14,
                            "level": "ERROR",
                            "image": "images/failure.JPG",
                        },
                        {"index": 15, "level": "INFO", "image": None},
                        {"index": 16, "level": "INFO", "image": "  "},
                    ],
                },
            ],
        }
    )


def test_references_preserve_provenance_and_prioritize_failures(testcase):
    original = deepcopy(testcase.to_dict())

    references = get_testcase_image_references(testcase)

    assert [item.log_index for item in references] == [13, 14, 12, 0]
    assert [item.module_run_id for item in references] == [
        "failed",
        "failed",
        "failed",
        "other",
    ]
    assert references[0].file_path == references[1].file_path
    assert references[0].module_name == "Failed"
    assert references[0].log_level == "FAILURE"
    assert testcase.to_dict() == original


def test_references_do_not_invent_missing_identifiers(testcase):
    testcase.modules[1].logs[1].index = None

    with pytest.raises(ValidationError):
        get_testcase_image_references(testcase)


def test_no_modules_produces_no_references():
    assert get_testcase_image_references(CaseModel()) == []


def test_reference_without_log_level_remains_available(testcase):
    testcase.modules[1].logs[1].level = None

    references = get_testcase_image_references(testcase)

    reference = next(item for item in references if item.log_index == 13)
    assert reference.file_path == "images/failure.JPG"
    assert reference.log_level is None


@pytest.fixture
def context(tmp_path):
    """Create an image context scoped to the temporary report directory.

    Args:
        tmp_path (Path): Temporary report directory.

    Returns:
        ImageInspectorContext: Image inspection scope.
    """
    return ImageInspectorAgent.make_context(
        lookup_path=str(tmp_path),
        report_name="Report",
        test_case_name="Case",
        test_case_id="case",
        test_case_run_id="run",
    )


def test_discovery_finds_all_supported_extensions(tmp_path, context):
    nested = tmp_path / "images"
    nested.mkdir()
    for name in ("a.JPG", "b.jpeg", "c.PNG", "d.WEBP", "other.gif"):
        (nested / name).write_bytes(b"pixels")

    result = find_images.func(SimpleNamespace(context=context))

    assert result["status"] == "success"
    assert [item["file_path"] for item in result["images"]] == [
        "images/a.JPG",
        "images/b.jpeg",
        "images/c.PNG",
        "images/d.WEBP",
    ]
    assert result["total_matches"] == 4
    assert not result["truncated"]
    assert find_images.tool_call_schema.model_json_schema()["properties"] == {}


@pytest.mark.parametrize("absolute", [False, True])
def test_referenced_jpg_precedes_report_banner(
    tmp_path,
    context,
    absolute,
):
    image = tmp_path / "images" / "failure.jpg"
    image.parent.mkdir()
    image.write_bytes(b"pixels")
    (tmp_path / "RanorexReport.png").write_bytes(b"banner")
    reference = str(image) if absolute else "images\\failure.jpg"
    context.image_references = [
        ReportImageReference(
            file_path=reference,
            module_run_id="module",
            module_name="Failed",
            log_index=13,
        )
    ]

    result = find_images.func(SimpleNamespace(context=context))

    assert result["images"][0] == {
        "file_path": "images/failure.jpg",
        "matches_report_reference": True,
    }
    loaded = load_image.func(
        result["images"][0]["file_path"],
        SimpleNamespace(context=context, tool_call_id="load"),
    )
    assert loaded.update["messages"][0].status == "success"


@pytest.mark.parametrize("path_kind", ["file", "missing"])
def test_invalid_directory_is_distinct_from_missing_images(
    tmp_path,
    context,
    path_kind,
):
    path = tmp_path / "report.rxlog.data"
    if path_kind == "file":
        path.write_text("<report />", encoding="utf-8")
    context.lookup_path = str(path)

    result = find_images.func(SimpleNamespace(context=context))

    assert result["status"] == "invalid_directory"
    assert result["images"] == []


def test_empty_directory_reports_completed_search(context):
    result = find_images.func(SimpleNamespace(context=context))

    assert result["status"] == "not_found"
    assert result["total_matches"] == 0
    assert not result["limitations"]


def test_discovery_marks_truncation_and_keeps_report_reference(
    tmp_path,
    context,
):
    for number in range(MAX_IMAGE_CANDIDATES + 1):
        (tmp_path / f"image-{number:03}.jpg").touch()
    context.image_references = [
        ReportImageReference(
            file_path=f"image-{MAX_IMAGE_CANDIDATES:03}.jpg",
            module_run_id="module",
            module_name="Failed",
            log_index=13,
        )
    ]

    result = find_images.func(SimpleNamespace(context=context))

    assert result["truncated"] is True
    assert result["total_matches"] == MAX_IMAGE_CANDIDATES + 1
    assert len(result["images"]) == MAX_IMAGE_CANDIDATES
    assert result["images"][0]["matches_report_reference"] is True


@pytest.mark.parametrize("partial", [False, True])
def test_walk_errors_are_reported(mocker, tmp_path, context, partial):
    image = tmp_path / "failure.jpg"
    image.touch()

    def walk(root, *, on_error):
        on_error(PermissionError("Cannot inspect nested directory"))
        if partial:
            yield root, [], [image.name]

    mocker.patch.object(Path, "walk", walk)

    result = find_images.func(SimpleNamespace(context=context))

    assert result["status"] == ("partial" if partial else "error")
    assert "Cannot inspect" in result["limitations"][0]


def test_image_input_retains_report_references_and_file_evidence(context):
    context.image_references = [
        ReportImageReference(
            file_path="images/failure.jpg",
            module_run_id="failed",
            module_name="Failed",
            log_index=13,
        )
    ]
    image_evidence = EvidenceItem(
        source=FileSource(
            source_type="file",
            file_path="images/failure.JPG",
            is_available=False,
        ),
        evidence_type="file",
        content="Failure screenshot reference",
    )
    other_evidence = EvidenceItem(
        source=FileSource(
            source_type="file",
            file_path="report.xml",
            is_available=False,
        ),
        evidence_type="file",
        content="Report reference",
    )
    request = InspectorInput(
        evidence_request=EvidenceRequest(
            target="Failure screenshot",
            objective="Inspect",
            preferred_types=[],
        ),
        existing_evidence_list=[image_evidence, other_evidence],
    )

    prepared = ImageInspectorAgent._prepare_input(request, context)
    payload = json.loads(prepared["messages"][0].content)

    assert payload["image_references"][0]["log_index"] == 13
    assert len(payload["existing_image_evidence_list"]) == 1
    assert (
        payload["existing_image_evidence_list"][0]["source"]["file_path"]
        == "images/failure.JPG"
    )
