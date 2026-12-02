"""Generate the mock ShopDemo report, screenshots, dataset records, and work items.

The mock repository files under mock/azure_dev_ops/repository are written by
hand; this script reads them only to place stack-trace line numbers.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from uuid import UUID, uuid5

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MOCK_DIR = PROJECT_ROOT / "mock"
TEMPLATE_PATH = PROJECT_ROOT / "templates" / "dataset_template.json"

REPORT_NAME = "ShopDemo_Test_20260105_090000"
APP_NAME = "ShopDemo"
APP_VERSION = "2.4.1"
PROJECT = "ShopDemo"
AREA_PATH = "ShopDemo\\Web"
VERSION_FIELD = "Custom.TargetVersion"
REPOSITORY = "ShopDemo.Tests"

MOCK_NAMESPACE = UUID("5d1c6f0e-2b7a-4e39-9c84-0f3a6b2d8e17")
logger = logging.getLogger(__name__)


def _rid(*parts: str) -> str:
    """Return a stable Ranorex-style execution ID.

    Args:
        *parts (str): Values identifying the activity.
    Returns:
        str: Sixteen hexadecimal characters.
    """
    return uuid5(MOCK_NAMESPACE, "|".join(parts)).hex[:16]


def _guid(*parts: str) -> str:
    """Return a stable GUID.

    Args:
        *parts (str): Values identifying the object.
    Returns:
        str: GUID text.
    """
    return str(uuid5(MOCK_NAMESPACE, "|".join(parts)))


# ============================== REPORT CONTENT ==================================
@dataclass(frozen=True)
class MockLog:
    """Describe one Ranorex log item."""

    level: str
    category: str
    message: str
    time: str
    image: str | None = None
    stacktrace: str | None = None


@dataclass(frozen=True)
class MockModule:
    """Describe one Ranorex test module."""

    name: str
    module_id: str
    result: str
    duration_ms: int
    logs: tuple[MockLog, ...]
    variables: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class MockTestCase:
    """Describe one Ranorex test case and its expected diagnosis."""

    name: str
    result: str
    modules: tuple[MockModule, ...]
    data: dict[str, str] = field(default_factory=dict)
    expectation: dict | None = None
    difficulty: str = "EASY"


def _line_of(repo_dir: Path, relative: str, marker: str) -> int:
    """Find the one-based line number containing a marker.

    Args:
        repo_dir (Path): Mock repository root.
        relative (str): File path relative to the repository root.
        marker (str): Text expected on the line.
    Returns:
        int: Line number.
    Raises:
        ValueError: The marker is absent.
    """
    lines = (repo_dir / relative).read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        if marker in line:
            return number
    raise ValueError(f"Marker {marker!r} not found in {relative}")


def _open_browser(case: str) -> MockModule:
    return MockModule(
        name="OpenBrowser",
        module_id="a0f1e2d3-0001-4c5b-8a79-6e5d4c3b2a10",
        result="Success",
        duration_ms=2140,
        variables={"BaseUrl": "https://shop-demo.test"},
        logs=(
            MockLog("Info", "Application", "Opening browser 'chrome' at 'https://shop-demo.test'.", "00:00.105"),
            MockLog("Success", "Validation", f"Page 'HomePage' loaded for {case}.", "00:02.031"),
        ),
    )


def build_test_cases(repo_dir: Path) -> list[MockTestCase]:
    """Build the four mock test cases.

    Args:
        repo_dir (Path): Mock repository root, for stack-trace line numbers.
    Returns:
        list[MockTestCase]: Test cases in report order.
    """
    sign_in_line = _line_of(repo_dir, "Modules/ClickSignIn.cs", "BtnSignIn.Click()")
    total_line = _line_of(repo_dir, "Modules/ValidateTotal.cs", "Validate.AttributeEqual")
    cart_line = _line_of(repo_dir, "Modules/AddToCart.cs", "CartPage.SelfInfo.WaitForExists")

    search = MockTestCase(
        name="Search_Product",
        result="Success",
        data={"SearchTerm": "wireless mouse"},
        modules=(
            _open_browser("Search_Product"),
            MockModule(
                name="SearchProduct",
                module_id="e93f5c28-0005-4d1a-8b42-2c7a9d3e8f56",
                result="Success",
                duration_ms=1830,
                variables={"SearchTerm": "wireless mouse"},
                logs=(
                    MockLog("Info", "Keyboard", "Typing 'wireless mouse' into 'HomePage.TxtSearch'.", "00:00.210"),
                    MockLog("Success", "Validation", "Found 12 results for 'wireless mouse'.", "00:01.744"),
                ),
            ),
        ),
    )

    login = MockTestCase(
        name="Login_Success",
        result="Failed",
        data={"Email": "demo.user@shop-demo.test"},
        difficulty="MEDIUM",
        modules=(
            _open_browser("Login_Success"),
            MockModule(
                name="EnterCredentials",
                module_id="f1a2b3c4-0006-4e7f-9a1b-3c5d7e9f1a27",
                result="Success",
                duration_ms=1420,
                variables={"Email": "demo.user@shop-demo.test"},
                logs=(
                    MockLog("Info", "Keyboard", "Typing 'demo.user@shop-demo.test' into 'LoginPage.TxtEmail'.", "00:00.180"),
                    MockLog("Info", "Keyboard", "Typing '********' into 'LoginPage.TxtPassword'.", "00:00.902"),
                ),
            ),
            MockModule(
                name="ClickSignIn",
                module_id="c41d7a90-0003-4b2e-8f61-7a2d9e0b5c34",
                result="Failed",
                duration_ms=10412,
                logs=(
                    MockLog("Info", "Mouse", "Clicking 'LoginPage.BtnSignIn'.", "00:00.095"),
                    MockLog(
                        "Failure",
                        "Element",
                        "Failed to find item 'ShopDemoRepository.LoginPage.BtnSignIn' within "
                        "the specified timeout of 10s. RanoreXPath: "
                        "/dom[@domain='shop-demo.test' and @page='login']//button[#'btn-sign-in']",
                        "00:10.398",
                        image="images/err_login_button.png",
                        stacktrace=(
                            "at Ranorex.Core.Repository.RepoItemInfo.Find()\n"
                            "at ShopDemo.Tests.Modules.ClickSignIn.Ranorex.Core.Testing.ITestModule.Run() "
                            f"in Modules\\ClickSignIn.cs:line {sign_in_line}"
                        ),
                    ),
                ),
            ),
        ),
        expectation={
            "root_cause_type": "EVOLUTION",
            "root_cause_description": (
                "The login page was redesigned in 2.4.1 (work item 1001): the 'Sign in' "
                "button was renamed to 'Continue' and its id changed from 'btn-sign-in' to "
                "'btn-continue'. The test repository item LoginPage.BtnSignIn still uses the "
                "old selector, so the test must be updated to the new UI."
            ),
            "evidence_list": [
                {"evidence_type": "log_message", "evidence_description": "Failed to find item 'ShopDemoRepository.LoginPage.BtnSignIn' with RanoreXPath button[#'btn-sign-in']."},
                {"evidence_type": "image_observation", "evidence_description": "The screenshot shows a login form whose submit button is labelled 'Continue' (id btn-continue)."},
                {"evidence_type": "file_content", "evidence_description": "Repository/ShopDemoRepository.rxrep.xml defines BtnSignIn as .//button[#'btn-sign-in']."},
                {"evidence_type": "other", "evidence_description": "Work item 1001 (User Story, 2.4.1) documents the button rename and id change."},
            ],
        },
    )

    checkout = MockTestCase(
        name="Checkout_Total",
        result="Failed",
        data={"Product": "Wireless Mouse", "UnitPrice": "24.95", "Qty": "2", "Shipping": "10.00"},
        difficulty="MEDIUM",
        modules=(
            _open_browser("Checkout_Total"),
            MockModule(
                name="AddProductToOrder",
                module_id="0b1c2d3e-0007-4f8a-9b2c-4d6e8f0a2b38",
                result="Success",
                duration_ms=2310,
                variables={"Product": "Wireless Mouse", "Qty": "2"},
                logs=(
                    MockLog("Info", "Mouse", "Selecting product 'Wireless Mouse' with quantity 2.", "00:00.240"),
                    MockLog("Success", "Validation", "Checkout page shows 2 x 'Wireless Mouse' at $24.95.", "00:02.115"),
                ),
            ),
            MockModule(
                name="ValidateTotal",
                module_id="b7c2e0d4-0002-4c1e-9a55-3d9f0c1a7e21",
                result="Failed",
                duration_ms=1210,
                variables={"UnitPrice": "24.95", "Qty": "2", "Shipping": "10.00"},
                logs=(
                    MockLog("Info", "Validation", "Reading total from 'CheckoutPage.LblTotal'.", "00:00.412"),
                    MockLog(
                        "Failure",
                        "Validation",
                        "Attribute 'InnerText' of element for item "
                        "'ShopDemoRepository.CheckoutPage.LblTotal' does not have the specified "
                        "value (actual='$69.90', expected='$59.90').",
                        "00:01.180",
                        image="images/err_checkout_total.png",
                        stacktrace=(
                            "at Ranorex.Validate.AttributeEqual(RepoItemInfo itemInfo, String name, Object value)\n"
                            "at ShopDemo.Tests.Modules.ValidateTotal.Ranorex.Core.Testing.ITestModule.Run() "
                            f"in Modules\\ValidateTotal.cs:line {total_line}"
                        ),
                    ),
                ),
            ),
        ),
        expectation={
            "root_cause_type": "APPLICATION_BUG",
            "root_cause_description": (
                "The application charges the $10.00 shipping fee once per item instead of once "
                "per order when quantity is greater than 1: 2 x $24.95 + 2 x $10.00 = $69.90 "
                "instead of $59.90. This matches open bug 1002 in 2.4.1; the test's expected "
                "value is correct."
            ),
            "evidence_list": [
                {"evidence_type": "log_message", "evidence_description": "Validation failed: actual '$69.90', expected '$59.90' for CheckoutPage.LblTotal."},
                {"evidence_type": "metadata", "evidence_description": "Data row: UnitPrice 24.95, Qty 2, Shipping 10.00."},
                {"evidence_type": "image_observation", "evidence_description": "The checkout screenshot lists shipping $10.00 twice and an order total of $69.90."},
                {"evidence_type": "code_snippet", "evidence_description": "ValidateTotal.cs computes expected = unitPrice * qty + shipping (shipping once per order)."},
                {"evidence_type": "other", "evidence_description": "Work item 1002 (Bug, 2.4.1): checkout total adds shipping fee twice when quantity > 1."},
            ],
        },
    )

    cart = MockTestCase(
        name="Add_To_Cart",
        result="Failed",
        data={"Product": "USB-C Hub"},
        difficulty="HARD",
        modules=(
            _open_browser("Add_To_Cart"),
            MockModule(
                name="AddToCart",
                module_id="d82e4b17-0004-4a9c-9e30-1b6f8c2d7e45",
                result="Failed",
                duration_ms=30455,
                variables={"Product": "USB-C Hub"},
                logs=(
                    MockLog("Info", "Mouse", "Clicking 'ProductPage.BtnAddToCart'.", "00:00.130"),
                    MockLog(
                        "Warn",
                        "Network",
                        "Browser console: POST http://cart-svc-02.shop-demo.test:8080/api/cart "
                        "failed: net::ERR_CONNECTION_REFUSED",
                        "00:00.982",
                    ),
                    MockLog(
                        "Failure",
                        "Timeout",
                        "Timeout of 30000ms exceeded while waiting for item "
                        "'ShopDemoRepository.CartPage' to exist.",
                        "00:30.441",
                        image="images/err_cart_timeout.png",
                        stacktrace=(
                            "at Ranorex.Core.Repository.RepoItemInfo.WaitForExists(Duration timeout)\n"
                            "at ShopDemo.Tests.Modules.AddToCart.Ranorex.Core.Testing.ITestModule.Run() "
                            f"in Modules\\AddToCart.cs:line {cart_line}"
                        ),
                    ),
                ),
            ),
        ),
        expectation={
            "root_cause_type": "ENVIRONMENT",
            "root_cause_description": (
                "The cart service on cart-svc-02 refused connections during the run "
                "(2026-01-05 09:00 UTC), which falls inside the planned cart-service migration "
                "cutover window of 08:30-10:00 UTC described in work item 1003. The product page "
                "never navigated to the cart, so the wait timed out. The test and application "
                "code are not at fault."
            ),
            "evidence_list": [
                {"evidence_type": "log_message", "evidence_description": "Warning: POST to cart-svc-02.shop-demo.test:8080/api/cart failed with ERR_CONNECTION_REFUSED."},
                {"evidence_type": "log_message", "evidence_description": "Timeout of 30000ms waiting for CartPage to exist."},
                {"evidence_type": "image_observation", "evidence_description": "The screenshot shows a 'Cart service unavailable' banner on the product page."},
                {"evidence_type": "other", "evidence_description": "Work item 1003 (Task): cart-service cutover to cart-svc-02 on 2026-01-05 08:30-10:00 UTC; service unavailable during cutover."},
            ],
        },
    )

    return [search, login, checkout, cart]


def build_report_xml(test_cases: list[MockTestCase]) -> ET.ElementTree:
    """Build a Ranorex-style report document.

    Args:
        test_cases (list[MockTestCase]): Test cases in report order.
    Returns:
        ET.ElementTree: Report XML.
    """
    failed = any(case.result == "Failed" for case in test_cases)
    root = ET.Element("report")
    run = ET.SubElement(
        root,
        "activity",
        {
            "type": "root",
            "rid": _rid(REPORT_NAME),
            "rxversion": "11.0.0",
            "osversion": "Windows 11 Pro (10.0.22631)",
            "user": "test-runner",
            "screenresolution": "1920x1080",
            "timestampiso": "2026-01-05T09:00:00+00:00",
            "result": "Failed" if failed else "Success",
            "durationms": str(
                sum(m.duration_ms for case in test_cases for m in case.modules)
            ),
        },
    )
    suite = ET.SubElement(
        run,
        "activity",
        {
            "type": "test-suite",
            "rid": _rid(REPORT_NAME, "suite"),
            "displayName": "ShopDemo_Regression",
            "result": "Failed" if failed else "Success",
        },
    )
    for case in test_cases:
        case_el = ET.SubElement(
            suite,
            "activity",
            {
                "type": "test-case",
                "rid": _rid(REPORT_NAME, case.name),
                "displayName": case.name,
                "headertext": case.name,
                "testcontainername": case.name,
                "testcontainerid": _guid("testcase", case.name),
                "result": case.result,
                "durationms": str(sum(m.duration_ms for m in case.modules)),
            },
        )
        if case.data:
            datarow = ET.SubElement(case_el, "datarow")
            for key, value in case.data.items():
                ET.SubElement(datarow, "field", {"name": key}).text = value
        for module in case.modules:
            module_el = ET.SubElement(
                case_el,
                "activity",
                {
                    "type": "test-module",
                    "rid": _rid(REPORT_NAME, case.name, module.name),
                    "displayName": module.name,
                    "modulename": module.name,
                    "moduleid": module.module_id,
                    "result": module.result,
                    "durationms": str(module.duration_ms),
                },
            )
            if module.variables:
                bindings = ET.SubElement(module_el, "varbindings")
                for key, value in module.variables.items():
                    ET.SubElement(bindings, "varbinding", {"name": key, "value": value})
            for index, log in enumerate(module.logs):
                attributes = {
                    "level": log.level,
                    "category": log.category,
                    "timeRelativeToTestModuleStartTime": log.time,
                }
                if log.image:
                    attributes["errimg"] = log.image
                item = ET.SubElement(module_el, "item", attributes)
                item.text = log.message
                if log.stacktrace:
                    ET.SubElement(
                        item,
                        "metainfo",
                        {"loglvl": log.level, "itemindex": str(index), "stacktrace": log.stacktrace},
                    )
    ET.indent(root, space="  ")
    return ET.ElementTree(root)


# ================================ SCREENSHOTS ===================================
def _draw_page(path: Path, url: str, title: str, lines: list[tuple[str, str]], banner: tuple[str, str] | None = None) -> None:
    """Draw a simple browser screenshot.

    Args:
        path (Path): Output PNG path.
        url (str): Address-bar text.
        title (str): Page heading.
        lines (list[tuple[str, str]]): Body text and fill color pairs.
        banner (tuple[str, str] | None, optional): Banner text and color.
            Defaults to None.
    """
    try:
        from PIL import Image, ImageDraw, ImageFont
    except ImportError as error:
        raise RuntimeError(
            "Pillow is required to draw mock screenshots: "
            "install an extra that includes it (uv sync --extra databricks) "
            "or run 'uv pip install pillow'."
        ) from error

    image = Image.new("RGB", (800, 500), "#ffffff")
    draw = ImageDraw.Draw(image)
    font = ImageFont.load_default(size=18)
    big = ImageFont.load_default(size=26)

    draw.rectangle((0, 0, 800, 44), fill="#e8eaed")
    draw.rounded_rectangle((70, 9, 780, 35), radius=12, fill="#ffffff")
    draw.text((86, 13), url, fill="#3c4043", font=font)
    draw.rectangle((0, 44, 800, 96), fill="#1f3a5f")
    draw.text((24, 58), "ShopDemo", fill="#ffffff", font=big)

    y = 116
    if banner is not None:
        draw.rectangle((24, y, 776, y + 44), fill=banner[1])
        draw.text((40, y + 12), banner[0], fill="#ffffff", font=font)
        y += 64
    draw.text((24, y), title, fill="#202124", font=big)
    y += 48
    for text, color in lines:
        if text.startswith("[button] "):
            label = text.removeprefix("[button] ")
            draw.rounded_rectangle((24, y, 224, y + 40), radius=6, fill="#1a73e8")
            draw.text((44, y + 10), label, fill="#ffffff", font=font)
            y += 56
            continue
        draw.text((24, y), text, fill=color, font=font)
        y += 32

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG")


def write_screenshots(report_dir: Path) -> None:
    """Write the screenshots referenced by failed logs.

    Args:
        report_dir (Path): Report directory.
    """
    images = report_dir / "images"
    _draw_page(
        images / "err_login_button.png",
        "https://shop-demo.test/login",
        "Sign in to your account",
        [
            ("Email:     demo.user@shop-demo.test", "#202124"),
            ("Password:  ********", "#202124"),
            ("[button] Continue", ""),
            ("<button id=\"btn-continue\">Continue</button>", "#5f6368"),
            ("New login experience - release 2.4.1", "#5f6368"),
        ],
    )
    _draw_page(
        images / "err_checkout_total.png",
        "https://shop-demo.test/checkout",
        "Checkout",
        [
            ("Wireless Mouse      2 x $24.95      $49.90", "#202124"),
            ("Shipping                            $10.00", "#202124"),
            ("Shipping                            $10.00", "#202124"),
            ("Order total                         $69.90", "#c5221f"),
            ("[button] Place order", ""),
        ],
    )
    _draw_page(
        images / "err_cart_timeout.png",
        "https://shop-demo.test/product/usb-c-hub",
        "USB-C Hub  -  $39.00",
        [
            ("7-in-1 USB-C hub with HDMI and card reader.", "#202124"),
            ("[button] Adding...", ""),
        ],
        banner=("Cart service unavailable. Please try again later.", "#c5221f"),
    )


# ================================ WORK ITEMS ====================================
def _work_item(item_id: int, rev: int, item_type: str, title: str, state: str, version: str, description: str, changed: str, *, tags: str = "", criteria: str = "", area: str = AREA_PATH, project: str = PROJECT) -> dict:
    return {
        "id": item_id,
        "rev": rev,
        "fields": {
            "System.Id": item_id,
            "System.Title": title,
            "System.WorkItemType": item_type,
            "System.TeamProject": project,
            "System.AreaPath": area,
            "System.IterationPath": f"{project}\\Release {'.'.join(version.split('.')[:2])}",
            VERSION_FIELD: version,
            "System.State": state,
            "System.Description": description,
            "Microsoft.VSTS.Common.AcceptanceCriteria": criteria,
            "System.Tags": tags,
            "System.ChangedDate": changed,
        },
    }


def build_work_items() -> dict:
    """Build mock work items for the ShopDemo project.

    Returns:
        dict: Organization, project, repository metadata, and work items.
    """
    items = [
        _work_item(
            1001, 4, "User Story",
            "Redesign login page: replace 'Sign in' button with 'Continue'",
            "Closed", "2.4.1",
            "<div>As part of the new login experience, the primary button on the login page is renamed "
            "from <b>Sign in</b> to <b>Continue</b>. The element id changes from <code>btn-sign-in</code> "
            "to <code>btn-continue</code>. UI automation selectors that use the old id must be updated.</div>",
            "2026-01-02T14:20:00Z",
            tags="login; ui; breaking-selector",
            criteria="<ul><li>Button text is 'Continue'.</li><li>Button id is 'btn-continue'.</li></ul>",
        ),
        _work_item(
            1002, 3, "Bug",
            "Checkout total adds shipping fee twice when quantity > 1",
            "Active", "2.4.1",
            "<div>Steps: add 2 units of any product and open checkout. Expected: shipping $10.00 is charged "
            "once per order. Actual: one shipping line is added per unit, e.g. 2 x $24.95 + 2 x $10.00 = "
            "$69.90 instead of $59.90. Introduced by the 2.4.1 order-pricing refactor.</div>",
            "2026-01-04T10:05:00Z",
            tags="checkout; pricing; regression",
        ),
        _work_item(
            1003, 5, "Task",
            "Migrate test environment cart-service to cart-svc-02",
            "Active", "2.4.1",
            "<div>Move the test environment cart-service to the new host <code>cart-svc-02.shop-demo.test</code>. "
            "Cutover window: <b>2026-01-05 08:30-10:00 UTC</b>. The cart API will refuse connections during "
            "the cutover. Test runs scheduled in this window may fail.</div>",
            "2026-01-05T08:25:00Z",
            tags="environment; infrastructure",
        ),
        _work_item(
            1004, 2, "User Story",
            "Add price-range filter to product search",
            "Closed", "2.4.1",
            "<div>Users can filter search results by minimum and maximum price.</div>",
            "2025-12-18T09:00:00Z",
            tags="search",
        ),
        _work_item(
            1005, 2, "Bug",
            "Dark mode: footer links have low contrast",
            "Resolved", "2.4.0",
            "<div>Footer links in dark mode fail WCAG AA contrast.</div>",
            "2025-12-10T16:40:00Z",
            tags="ui; accessibility",
        ),
        _work_item(
            1006, 3, "Task",
            "Upgrade Ranorex to 11.0 on test agents",
            "Closed", "2.4.1",
            "<div>All test agents were upgraded to Ranorex 11.0.0. No selector changes are expected.</div>",
            "2025-12-20T11:15:00Z",
            tags="test-infrastructure",
        ),
        _work_item(
            1007, 1, "Bug",
            "Search suggestions flicker on slow networks",
            "New", "2.4.1",
            "<div>The suggestion dropdown re-renders repeatedly when the network is throttled.</div>",
            "2026-01-03T13:30:00Z",
            tags="search; ui",
        ),
        _work_item(
            1008, 6, "Bug",
            "Checkout total rounding error for percentage discounts",
            "Closed", "2.3.0",
            "<div>Totals were off by $0.01 when a percentage discount applied. Fixed in 2.3.0.</div>",
            "2025-10-02T08:10:00Z",
            tags="checkout; pricing",
        ),
    ]
    return {
        "organization": "example-org",
        "project": PROJECT,
        "repository": {
            "name": REPOSITORY,
            "id": _guid("repository", REPOSITORY),
            "default_branch": "main",
            "commit": uuid5(MOCK_NAMESPACE, "commit|main").hex + uuid5(MOCK_NAMESPACE, "commit|tail").hex[:8],
        },
        "work_items": items,
    }


# ============================== DATASET RECORDS =================================
def build_dataset_records(report_path: Path, test_cases: list[MockTestCase]) -> list[dict]:
    """Build audited dataset records for the failed mock test cases.

    Args:
        report_path (Path): Generated report path.
        test_cases (list[MockTestCase]): Mock test-case definitions.
    Returns:
        list[dict]: Dataset records in report order.
    """
    from parser.report_loader import load_report
    from scripts.make_dataset_record import build_dataset_record, load_dataset_template

    template = load_dataset_template(TEMPLATE_PATH)
    _, report = load_report(report_path)
    expectations = {case.name: case for case in test_cases}
    doc_path = (
        report_path.relative_to(PROJECT_ROOT)
        if report_path.is_relative_to(PROJECT_ROOT)
        else report_path
    )
    records = []
    for test_case in report.testcases:
        definition = expectations[test_case.name]
        if definition.expectation is None:
            continue
        record = build_dataset_record(
            report,
            test_case,
            doc_path,
            APP_NAME,
            APP_VERSION,
            template,
        )
        record["expectations"] = definition.expectation
        record["tags"].update(
            status="AUDITED",
            difficulty=definition.difficulty,
            root_cause_type=definition.expectation["root_cause_type"],
        )
        records.append(record)
    return records


def generate(mock_dir: Path) -> Path:
    """Write every generated mock artifact.

    Args:
        mock_dir (Path): Mock data root.
    Returns:
        Path: Generated report path.
    """
    repo_dir = mock_dir / "azure_dev_ops" / "repository"
    report_dir = mock_dir / "report" / REPORT_NAME
    report_dir.mkdir(parents=True, exist_ok=True)

    test_cases = build_test_cases(repo_dir)
    report_path = report_dir / f"{REPORT_NAME}.rxlog.data"
    build_report_xml(test_cases).write(report_path, encoding="utf-8", xml_declaration=True)
    write_screenshots(report_dir)

    (mock_dir / "azure_dev_ops" / "work_items.json").write_text(
        json.dumps(build_work_items(), indent=2) + "\n", encoding="utf-8"
    )
    (mock_dir / "report" / "dataset_records.json").write_text(
        json.dumps(build_dataset_records(report_path, test_cases), indent=2) + "\n",
        encoding="utf-8",
    )
    return report_path


def main(argv: list[str] | None = None) -> int:
    """Generate mock data.

    Args:
        argv (list[str] | None, optional): Command arguments. Defaults to
            None, which uses the process arguments.
    Returns:
        int: Zero on success or one on failure.
    """
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument(
        "--mock-dir",
        type=Path,
        default=DEFAULT_MOCK_DIR,
        help="Mock data root containing azure_dev_ops/repository. Default: mock.",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    try:
        report_path = generate(args.mock_dir.resolve())
    except Exception:
        logger.exception("Mock data generation failed.")
        return 1
    logger.info("Wrote mock report: %s", report_path)
    return 0


if __name__ == "__main__":
    sys.exit(main())
