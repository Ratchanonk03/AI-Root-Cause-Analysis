"""Verify bounded report navigation and resource-owned tools."""

import pytest
from pydantic import ValidationError

from resources.report_resources import ReportResources


def test_navigation_preserves_order_and_original_indexes(report_resources):
    """Separate pagination positions from original source indexes.

    Args:
        report_resources (ReportResources): Bound report fixture.
    """
    first = report_resources.list_modules("case-run", limit=1)
    assert first["modules"][0]["name"] == "UpdateTestDetail"
    assert first["next_offset"] == 1
    second = report_resources.list_modules("case-run", offset=1, limit=1)
    assert second["modules"][0]["result"] == "FAILED"
    result = report_resources.get_module(
        "case-run",
        "update-run",
        offset=1,
        limit=1,
    )
    assert result["module"]["data"] == {"setSelectSet": "4"}
    assert result["logs"][0]["position"] == 1
    assert result["logs"][0]["source"]["log_index"] == 20
    assert result["next_offset"] is None
    assert result["total"] == 2


@pytest.mark.parametrize(
    "offset,limit", [(-1, 1), (0, 0), (0, 101), (True, 1)]
)
def test_invalid_pages_return_feedback(report_resources, offset, limit):
    """Reject invalid page sizes and positions.

    Args:
        report_resources (ReportResources): Bound report fixture.
        offset (Any): Candidate position.
        limit (int): Candidate page size.
    """
    assert (
        report_resources.list_testcases(offset=offset, limit=limit)["status"]
        == "invalid_request"
    )
    assert (
        report_resources.get_module(
            "case-run",
            "update-run",
            offset=offset,
            limit=limit,
        )["status"]
        == "invalid_request"
    )


def test_unknown_and_exhausted_pages(report_resources):
    """Distinguish missing identifiers from an empty final page.

    Args:
        report_resources (ReportResources): Bound report fixture.
    """
    assert report_resources.list_modules("missing")["status"] == "not_found"
    assert (
        report_resources.get_module("case-run", "missing")["status"]
        == "not_found"
    )
    result = report_resources.get_module("case-run", "update-run", offset=99)
    assert result["status"] == "success"
    assert result["logs"] == []
    assert result["next_offset"] is None


def test_literal_search_is_scoped_bounded_and_source_backed(report_resources):
    """Find exact substrings without semantic or regex interpretation.

    Args:
        report_resources (ReportResources): Bound report fixture.
    """
    matches = report_resources.search(
        "EXPECTED set 4", 1, testcase_run_id="case-run"
    )
    assert matches[0]["source"]["module_run_id"] == "validation-run"
    assert matches[0]["source"]["log_index"] == 40
    assert report_resources.search("Expected.*4", 5) == []
    assert len(report_resources.search("Set", 1)) == 1
    assert (
        report_resources.search(
            "Only other",
            5,
            testcase_run_id="case-run",
        )
        == []
    )
    assert (
        report_resources.search("Only other", 5)[0]["source"][
            "testcase_run_id"
        ]
        == "other-run"
    )


@pytest.mark.parametrize("query,k", [(" ", 1), ("Set", 0), ("Set", True)])
def test_invalid_search_arguments(report_resources, query, k):
    """Reject empty searches and invalid match limits.

    Args:
        report_resources (ReportResources): Bound report fixture.
        query (str): Candidate query.
        k (Any): Candidate match limit.
    """
    with pytest.raises(ValueError):
        report_resources.search(query, k)


def test_exact_log_lookup_preserves_neighboring_actions(report_resources):
    """Retrieve windows by original index rather than list offset.

    Args:
        report_resources (ReportResources): Bound report fixture.
    """
    result = report_resources.get_log_context("case-run", "validation-run", 40)
    assert [log["index"] for log in result["logs"]] == [30, 40, 50]
    assert (
        report_resources.get_log_context("case-run", "validation-run", 1)[
            "status"
        ]
        == "not_found"
    )
    assert (
        report_resources.get_log_context(
            "case-run",
            "validation-run",
            40,
            before=6,
        )["status"]
        == "invalid_request"
    )


def test_factory_exposes_docstrings_and_bound_scope(report_resources):
    """Expose only model arguments and preserve default target scope.

    Args:
        report_resources (ReportResources): Bound report fixture.
    """
    tools = {
        tool.name: tool
        for tool in report_resources.get_tools(testcase_run_id="case-run")
    }
    assert set(tools) == {
        "list_report_testcases",
        "list_report_modules",
        "get_report_module",
        "get_log",
        "search_log",
    }
    for tool in tools.values():
        assert tool.description
        assert not {"self", "runtime", "resource"}.intersection(tool.args)
    search = tools["search_log"]
    assert search.invoke({"query": "Only other", "k": 1}) == []
    assert search.invoke({"query": "Only other", "k": 1, "scope": "report"})
    assert (
        search.invoke({"query": " ", "k": 1})[0]["status"] == "invalid_request"
    )
    with pytest.raises(ValueError, match="absent"):
        report_resources.get_tools(testcase_run_id="missing")


def test_resource_tools_do_not_leak_between_reports(
    report_resources, navigation_report
):
    """Keep closures bound to the report that created them.

    Args:
        report_resources (ReportResources): Original resource.
        navigation_report (ReportModel): Original parsed report.
    """
    from copy import deepcopy

    other_report = deepcopy(navigation_report)
    other_report.name = "Second report"
    second = ReportResources(report=other_report)
    for resource in (report_resources, second):
        tools = {
            tool.name: tool
            for tool in resource.get_tools(testcase_run_id="case-run")
        }
        result = tools["get_report_module"].invoke(
            {
                "testcase_run_id": "case-run",
                "module_run_id": "update-run",
            }
        )
        assert (
            result["logs"][0]["source"]["report_name"] == resource.report.name
        )


def test_resource_rejects_vector_store(navigation_report):
    """Make obsolete resource construction explicit.

    Args:
        navigation_report (ReportModel): Parsed report fixture.
    """
    with pytest.raises(ValidationError):
        ReportResources(report=navigation_report, vector_store=object())
