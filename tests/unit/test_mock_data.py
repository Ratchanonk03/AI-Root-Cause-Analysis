"""Verify the bundled mock report and mock Azure DevOps adapter."""

import json
import shutil
from pathlib import Path

import pytest

import graphs.runner as runner
from config import ApplicationConfig
from llms.agents.code_inspector.tools import CodeSearchWrapper
from llms.agents.image_inspector.image_references import (
    get_testcase_image_references,
)
from parser.models.enums import Result
from parser.report_loader import load_report
from resources.azure_dev_ops.resource import AzureDevOpsResources
from scripts import generate_mock_data, run_graph_mock
from scripts.mock_azure_dev_ops import MockAzureDevOpsMCP, mock_azure_dev_ops

PROJECT_ROOT = Path(__file__).resolve().parents[2]
MOCK_DIR = PROJECT_ROOT / "mock"
DATA_DIR = MOCK_DIR / "azure_dev_ops"
REPORT_DIR = MOCK_DIR / "report" / generate_mock_data.REPORT_NAME
REPORT_PATH = REPORT_DIR / f"{generate_mock_data.REPORT_NAME}.rxlog.data"
FAILED_CASES = ["Login_Success", "Checkout_Total", "Add_To_Cart"]


@pytest.fixture
def application():
    """Load the mock application context.

    Returns:
        ApplicationConfig: The shop_demo application.
    """
    return ApplicationConfig.from_yaml(
        PROJECT_ROOT / "configs" / "agent_contexts.yaml",
        context_key="shop_demo",
        project_root=PROJECT_ROOT,
    )


@pytest.fixture
def mcp():
    """Create a mock adapter over the bundled data.

    Returns:
        MockAzureDevOpsMCP: Mock adapter.
    """
    return MockAzureDevOpsMCP(DATA_DIR, organization="example-org")


def test_mock_report_parses_with_failed_cases_and_images():
    _, report = load_report(REPORT_PATH)

    assert report.name == generate_mock_data.REPORT_NAME
    assert [case.name for case in report.get_testcases(Result.FAILED)] == FAILED_CASES
    assert report.get_testcase_by_name("Search_Product").result == Result.SUCCESS
    for name in FAILED_CASES:
        references = get_testcase_image_references(report.get_testcase_by_name(name))
        assert references
        assert (REPORT_DIR / references[0].file_path).is_file()


def test_mock_dataset_records_match_report():
    _, report = load_report(REPORT_PATH)
    records = json.loads(
        (MOCK_DIR / "report" / "dataset_records.json").read_text(encoding="utf-8")
    )

    assert [record["tags"]["test_case_name"] for record in records] == FAILED_CASES
    for record in records:
        case = report.get_testcase_by_name(record["tags"]["test_case_name"])
        assert record["tags"]["status"] == "AUDITED"
        assert record["tags"]["test_case_run_id"] == case.run_id
        assert record["tags"]["report_run_id"] == report.id
        assert (PROJECT_ROOT / record["source"]["document"]["doc_uri"]).is_file()
        assert record["expectations"]["root_cause_type"] in {
            "EVOLUTION",
            "APPLICATION_BUG",
            "ENVIRONMENT",
        }


def test_generator_reproduces_committed_report_and_work_items(tmp_path):
    shutil.copytree(DATA_DIR / "repository", tmp_path / "azure_dev_ops" / "repository")

    report_path = generate_mock_data.generate(tmp_path)

    assert report_path.read_text(encoding="utf-8") == REPORT_PATH.read_text(encoding="utf-8")
    assert json.loads(
        (tmp_path / "azure_dev_ops" / "work_items.json").read_text(encoding="utf-8")
    ) == json.loads((DATA_DIR / "work_items.json").read_text(encoding="utf-8"))


def test_stack_traces_point_at_mock_repository_lines():
    _, report = load_report(REPORT_PATH)
    module = report.get_testcase_by_name("Checkout_Total").modules[-1]
    trace = next(log.meta["stacktrace"] for log in module.logs if log.meta)
    line = int(list(trace.values())[-1].rsplit("line ", 1)[1])

    source = (DATA_DIR / "repository" / "Modules" / "ValidateTotal.cs").read_text(
        encoding="utf-8"
    )
    assert "Validate.AttributeEqual" in source.splitlines()[line - 1]


@pytest.mark.anyio
async def test_mock_snapshot_excludes_out_of_scope_work_item(application, mcp):
    resources = AzureDevOpsResources(
        azure_dev_ops_mcp=mcp, scope=application.work_items
    )

    snapshot = await resources.prepare()
    details = await resources.get_details([1002, 1008])

    assert 1008 not in snapshot.work_item_ids
    assert {1001, 1002, 1003} <= set(snapshot.work_item_ids)
    assert [item["id"] for item in details["items"]] == [1002]
    assert details["excluded_or_unavailable_ids"] == [1008]


@pytest.mark.anyio
async def test_mock_fetch_returns_only_requested_fields(mcp):
    records = await mcp.fetch_work_item_records(
        "ShopDemo", [1003, 9999, 1001], fields=["System.Title"]
    )

    assert [record["id"] for record in records] == [1003, 1001]
    assert all(set(record["fields"]) == {"System.Title"} for record in records)
    with pytest.raises(ValueError):
        await mcp.fetch_work_item_records("ShopDemo", [0], fields=["System.Title"])


@pytest.mark.anyio
async def test_mock_search_code_survives_code_search_wrapper(mcp):
    tools = {
        tool.name: tool
        for tool in await mcp.list_tools(
            toolsets=["core", "search", "repositories"], read_only=True
        )
    }

    wrapped = CodeSearchWrapper()(tools["search_code"])
    output = await wrapped.ainvoke({"searchText": "BtnSignIn", "project": "ShopDemo"})
    body = output[output.index("{") : output.rindex("}") + 1]

    paths = [result["path"] for result in json.loads(body)["results"]]
    assert "/Repository/ShopDemoRepository.rxrep.xml" in paths
    assert set(tools) == {
        "search_code",
        "repo_file",
        "repo_repository",
        "repo_branch",
        "core_list_projects",
    }


@pytest.mark.anyio
async def test_mock_repo_file_reads_and_rejects_escape(mcp):
    tools = {tool.name: tool for tool in await mcp.list_tools(toolsets="all")}

    content = await tools["repo_file"].ainvoke(
        {
            "action": "get_content",
            "repositoryId": "ShopDemo.Tests",
            "path": "/Modules/ValidateTotal.cs",
            "version": "main",
            "versionType": "branch",
        }
    )
    escaped = await tools["repo_file"].ainvoke(
        {
            "action": "get_content",
            "repositoryId": "ShopDemo.Tests",
            "path": "../../work_items.json",
        }
    )

    assert "Validate.AttributeEqual" in content
    assert "outside the repository" in escaped


def test_mock_context_manager_patches_and_restores_runner():
    original = runner.AzureDevOpsMCP

    with mock_azure_dev_ops(DATA_DIR):
        adapter = runner.AzureDevOpsMCP(organization="example-org")

    assert isinstance(adapter, MockAzureDevOpsMCP)
    assert runner.AzureDevOpsMCP is original


def test_run_graph_mock_forwards_arguments_under_patch(monkeypatch):
    seen = {}

    def fake_main(argv):
        seen["argv"] = argv
        seen["adapter"] = runner.AzureDevOpsMCP(organization="example-org")
        return 0

    monkeypatch.setattr("scripts.run_graph.main", fake_main)

    code = run_graph_mock.main(
        ["--mock-data", str(DATA_DIR), "--report-xml", "r.rxlog.data", "--testcase", "X"]
    )

    assert code == 0
    assert seen["argv"] == ["--report-xml", "r.rxlog.data", "--testcase", "X"]
    assert isinstance(seen["adapter"], MockAzureDevOpsMCP)


def test_run_graph_mock_rejects_missing_mock_directory(tmp_path):
    with pytest.raises(SystemExit):
        run_graph_mock.main(["--mock-data", str(tmp_path / "missing")])
