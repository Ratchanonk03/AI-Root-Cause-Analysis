"""Render recorded investigation data as a self-contained HTML document."""

import hashlib
import html
import json
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlsplit

from reporting.adapters import budget_reached, collection, decode_object
from reporting.models import AnalysisReportCase

INSPECTORS = {
    "report": "Report",
    "image": "Image",
    "code": "Code",
    "azure_dev_ops": "Azure DevOps",
}

STYLE = """
:root { color-scheme: light; font-family: system-ui, sans-serif;
  color: #233044; background: #f3f5f8; line-height: 1.55; }
body { max-width: 1160px; margin: auto; padding: 28px; }
h1, h2, h3 { line-height: 1.25; color: #15243a; }
h1 { margin-bottom: 8px; } h2 { margin-top: 28px; }
article, .overview { background: white; border: 1px solid #dde3ec;
  border-radius: 12px; padding: 24px; margin: 24px 0; }
table { width: 100%; border-collapse: collapse; margin: 12px 0 20px;
  font-size: .93rem; }
th, td { padding: 10px 12px; text-align: left; vertical-align: top;
  border-bottom: 1px solid #e2e7ef; }
th { background: #f1f4f8; font-weight: 650; }
details { margin: 10px 0; border: 1px solid #dce3ed;
  border-radius: 8px; padding: 12px 16px; background: #fff; }
details details { margin-left: 12px; background: #fafbfd; }
summary { cursor: pointer; font-weight: 600; overflow-wrap: anywhere; }
details[open] > summary { margin-bottom: 12px; }
article > details { margin: 0; border: 0; padding: 0; }
article > details > summary {
  font-size: 1.5rem; line-height: 1.25; color: #15243a;
}
a { color: #175fc2; text-underline-offset: 3px; overflow-wrap: anywhere; }
.text { white-space: pre-wrap; overflow-wrap: anywhere; }
.muted { color: #617084; font-size: .92rem; }
.notice { background: #fff4d8; border-left: 4px solid #d58b13;
  padding: 12px 16px; margin: 14px 0; }
.error { background: #fff0ef; border-left: 4px solid #bc3931;
  padding: 12px 16px; }
.badge { display: inline-block; background: #edf2f9; border-radius: 5px;
  padding: 2px 8px; margin: 2px 5px 2px 0; font-size: .85rem; }
.favored { background: #def3e9; color: #135e42; }
.rejected { background: #f8e6e5; color: #8e332c; }
dt { color: #617084; } dd { margin: 0 0 10px; overflow-wrap: anywhere; }
code { overflow-wrap: anywhere; white-space: pre-wrap; }
pre { white-space: pre-wrap; overflow-wrap: anywhere; background: #f1f4f8;
  padding: 12px; border-radius: 6px; }
:target { scroll-margin-top: 20px; outline: 2px solid #83b6ff; }
@media (max-width: 650px) {
  body { padding: 10px; } article, .overview { padding: 14px; }
  .table { overflow-x: auto; } details { padding: 10px; }
}
@media print {
  body { background: white; padding: 0; } article { break-before: page; }
  details { break-inside: avoid; }
}
"""

NAVIGATION_SCRIPT = """
function revealTarget() {
  const target = document.getElementById(location.hash.slice(1));
  if (!target) return;
  for (let node = target; node; node = node.parentElement) {
    if (node.tagName === 'DETAILS') node.open = true;
  }
  target.scrollIntoView({block: 'start'});
}
window.addEventListener('hashchange', revealTarget);
document.addEventListener('click', event => {
  const link = event.target.closest('a[href^="#"]');
  if (link) setTimeout(revealTarget, 0);
});
revealTarget();
"""


def _text(value: Any) -> str:
    return html.escape(str(value), quote=True)


def _paragraph(value: Any, class_name: str = "text") -> str:
    return f'<p class="{class_name}">{_text(value)}</p>'


def _details(
    title: str,
    body: str,
    *,
    expanded: bool = False,
    anchor: str | None = None,
) -> str:
    opened = " open" if expanded else ""
    identity = f' id="{anchor}"' if anchor else ""
    return (
        f"<details{identity}{opened}><summary>{_text(title)}</summary>"
        f"{body}</details>"
    )


def _table(headers: Sequence[str], rows: list[list[str]]) -> str:
    head = "".join(f"<th>{_text(value)}</th>" for value in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{value}</td>" for value in row) + "</tr>"
        for row in rows
    )
    return (
        f'<div class="table"><table><thead><tr>{head}</tr></thead>'
        f"<tbody>{body}</tbody></table></div>"
    )


def _fields(values: list[tuple[str, Any]]) -> str:
    return (
        "<dl>"
        + "".join(
            f"<dt>{_text(label)}</dt><dd>{_text(value)}</dd>"
            for label, value in values
            if value is not None
        )
        + "</dl>"
    )


def _recorded_list(value: Any) -> str:
    if value is None:
        return _paragraph("Not recorded.", "muted")
    if not isinstance(value, list):
        return _paragraph(value)
    if not value:
        return _paragraph("None reported.", "muted")
    return (
        "<ul>"
        + "".join(f'<li class="text">{_text(item)}</li>' for item in value)
        + "</ul>"
    )


def _budget_label(value: bool | None) -> str:
    return "Not recorded" if value is None else str(value)


def _external_url(value: Any) -> bool:
    if not isinstance(value, str):
        return False
    try:
        parsed = urlsplit(value)
        return parsed.scheme in ("http", "https") and bool(parsed.netloc)
    except ValueError:
        return False


def render_investigation_report(
    cases: Sequence[AnalysisReportCase],
    *,
    title: str = "Root Cause Investigation",
) -> str:
    """Render recorded analyses as standalone HTML.

    Args:
        cases (Sequence[AnalysisReportCase]): Cases to include.
        title (str, optional): Report title.
            Defaults to "Root Cause Investigation".
    Returns:
        str: Complete HTML document.
    """
    renderers = [
        _CaseRenderer(case, index + 1) for index, case in enumerate(cases)
    ]
    rows = []
    for renderer in renderers:
        case = renderer.case
        diagnosis = case.diagnosis or {}
        rows.append(
            [
                f'<a href="#{renderer.prefix}">{_text(renderer.name)}</a>',
                _text(case.case_id),
                _text(diagnosis.get("type", "No conclusion produced")),
                _text("Loading error" if case.error else renderer.stop_reason),
            ]
        )
    overview = (
        '<section class="overview"><h2>Cases</h2>'
        + _table(
            ["Test case", "Case ID", "Model category", "Investigation"], rows
        )
        + ("" if cases else _paragraph("No cases included."))
        + "</section>"
    )
    content = "".join(renderer.render() for renderer in renderers)
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>{_text(title)}</title><style>{STYLE}</style></head><body>"
        f"<h1>{_text(title)}</h1>"
        '<p class="muted">Recorded model output · expandable facts, '
        "evidence, and inspections</p>"
        f"{overview}{content}<script>{NAVIGATION_SCRIPT}</script></body></html>"
    )


class _CaseRenderer:
    def __init__(self, case: AnalysisReportCase, position: int) -> None:
        self.case = case
        self.prefix = f"case-{position}"
        self.state = case.state or {}
        self.diagnosis = case.diagnosis or {}
        self.name = str(case.metadata.get("testcase_name") or case.case_id)
        self.facts = {
            **collection(self.state.get("facts")),
            **collection(self.diagnosis.get("facts")),
        }
        self.evidence = {
            **collection(self.state.get("evidences")),
            **collection(self.diagnosis.get("evidence_list")),
        }
        self.hypotheses = collection(self.state.get("hypotheses"))
        self.gaps = collection(self.state.get("gaps"))
        self.attempts = self.state.get("inspection_attempts") or []
        self.history_recorded = isinstance(
            self.state.get("inspection_attempts"), list
        )
        feedback = case.metadata.get("budget_feedback")
        self.feedback = feedback if isinstance(feedback, dict) else {}
        self.labels = {}
        for kind, items, prefix in (
            ("fact", self.facts, "F"),
            ("evidence", self.evidence, "E"),
            ("hypothesis", self.hypotheses, "H"),
            ("gap", self.gaps, "G"),
        ):
            for index, (item_id, item) in enumerate(items.items(), start=1):
                self.labels[(kind, item_id)] = str(
                    item.get("alias")
                    or (
                        item_id
                        if item_id.startswith(prefix) and item_id[1:].isdigit()
                        else f"{prefix}{index}"
                    )
                )
        self.occurrences: dict[str, int] = {}

    @property
    def stop_reason(self) -> str:
        reason = self.state.get("stop_reason")
        return {
            "budget_reached": "Incomplete — evidence budget reached",
            "conclusion_supported": "Conclusion supported",
            "gaps_blocked": "Gaps blocked",
            "exhausted": "Investigation exhausted",
        }.get(reason, str(reason or "Not recorded"))

    def _anchor(self, kind: str, item_id: str) -> str:
        digest = hashlib.sha256(str(item_id).encode()).hexdigest()[:16]
        return f"{self.prefix}-{kind}-{digest}"

    def _occurrence(self, kind: str, item_id: str) -> str:
        base = self._anchor(kind, item_id)
        count = self.occurrences.get(base, 0)
        self.occurrences[base] = count + 1
        return base if count == 0 else f"{base}-{count + 1}"

    def _label(self, kind: str, item_id: str) -> str:
        return self.labels.get((kind, str(item_id)), str(item_id))

    def _link(self, kind: str, item_id: str) -> str:
        if kind == "gap" and str(item_id) not in self.gaps:
            return _text(f"Missing referenced gap: {item_id}")
        return (
            f'<a href="#{self._anchor(kind, item_id)}">'
            f"{_text(self._label(kind, item_id))}</a>"
        )

    def render(self) -> str:
        body = _fields(
            [
                ("Case ID", self.case.case_id),
                ("Report", self.case.metadata.get("report_name")),
                ("Test result", self.case.metadata.get("test_result")),
                ("Test duration (ms)", self.case.metadata.get("duration_ms")),
            ]
        )
        if self.case.error:
            body += _paragraph(self.case.error, "error")
        for warning in self.case.warnings:
            body += _paragraph(warning, "notice")
        if not self.case.error:
            body += self._conclusion()
            body += self._inspectors()
            body += self._hypotheses()
            body += self._evaluation()
        body += self._source_run()
        content = _details(self.name, body, anchor=self.prefix)
        return f"<article>{content}</article>"

    def _conclusion(self) -> str:
        body = "<h3>Conclusion</h3>"
        if self.state.get("stop_reason") == "budget_reached":
            body += _paragraph(
                "Investigation incomplete — evidence budget reached. "
                "Open hypotheses and questions retain their recorded status.",
                "notice",
            )
        if not self.diagnosis:
            return body + _paragraph("No conclusion produced.")
        confidence = self.diagnosis.get("confidence")
        if type(confidence) in (int, float) and 0 <= confidence <= 1:
            confidence = f"{confidence:.0%}"
        body += _fields(
            [
                ("Model category", self.diagnosis.get("type", "Not recorded")),
                ("Model confidence", confidence),
                ("Investigation stopped", self.stop_reason),
            ]
        )
        for key in ("description", "reason"):
            if self.diagnosis.get(key):
                body += _details(
                    key.capitalize(), _paragraph(self.diagnosis[key])
                )
        if self.case.state is None:
            body += self._reasons(self.diagnosis, "supports")
            body += self._reasons(self.diagnosis, "contradicts")
            if "limitations" in self.diagnosis:
                body += _details(
                    "Conclusion limitations",
                    self._structured_limitations(
                        self.diagnosis["limitations"]
                    ),
                )
        return body

    def _structured_limitations(self, limitations: Any) -> str:
        if not isinstance(limitations, list):
            return _paragraph(limitations)
        if not limitations:
            return _paragraph("None reported.", "muted")
        return "".join(
            _fields(
                [
                    (key.replace("_", " ").capitalize(), value)
                    for key, value in item.items()
                ]
            )
            if isinstance(item, dict)
            else _paragraph(item)
            for item in limitations
        )

    def _inspectors(self) -> str:
        rows = []
        details = []
        coverage = {
            item.get("inspector"): item
            for item in self.diagnosis.get("inspection_coverage") or []
            if isinstance(item, dict)
        }
        for inspector, label in INSPECTORS.items():
            attempts = [
                item
                for item in self.attempts
                if item.get("inspector") == inspector
            ]
            aggregate = coverage.get(inspector, {})
            count = self._invocation_count(attempts, aggregate)
            outcomes = {
                str(item.get("outcome", "Not recorded")) for item in attempts
            }
            outcome = (
                "Mixed"
                if len(outcomes) > 1
                else next(iter(outcomes))
                if outcomes
                else aggregate.get("last_outcome")
                or aggregate.get("status")
                or ("Not inspected" if count == 0 else "Not included in input")
            )
            targets = list(
                dict.fromkeys(
                    str(
                        item.get("input", {})
                        .get("evidence_request", {})
                        .get("target", "Not recorded")
                    )
                    for item in attempts
                )
            )
            budget = self._aggregate_budget(attempts)
            if not attempts and count == 0:
                budget = "—"
            anchor = self._anchor("inspector", inspector)
            rows.append(
                [
                    f'<a href="#{anchor}">{_text(label)}</a>',
                    _text(count),
                    _text("; ".join(targets)) if targets else "—",
                    _text(outcome),
                    _text(budget),
                ]
            )
            detail = "".join(
                self._invocation(item, index + 1)
                for index, item in enumerate(attempts)
            )
            if aggregate.get("explanation"):
                detail += _paragraph(aggregate["explanation"])
            if not attempts:
                detail += _paragraph(
                    "No invocations executed."
                    if count == 0
                    else "Detailed inspection history not included in input.",
                    "muted",
                )
            details.append(
                _details(
                    f"{label} inspector · {count} invocations",
                    detail,
                    anchor=anchor,
                )
            )
        return (
            "<h3>Inspector usage</h3>"
            + _table(
                [
                    "Inspector",
                    "Invocations",
                    "What it checked",
                    "Outcome",
                    "Budget reached",
                ],
                rows,
            )
            + "".join(details)
        )

    def _invocation_count(
        self, attempts: list[dict], coverage: dict
    ) -> int | str:
        if attempts and all(
            type(item.get("executed")) is bool for item in attempts
        ):
            return sum(item["executed"] for item in attempts)
        count = coverage.get("executed_count")
        if type(count) is int and count >= 0:
            return count
        if not attempts and self.history_recorded:
            return 0
        return "Not recorded"

    def _aggregate_budget(self, attempts: list[dict]) -> str:
        if not attempts:
            return "—" if self.history_recorded else "Not recorded"
        values = [
            budget_reached(item, self.feedback.get(str(item.get("id"))))
            for item in attempts
        ]
        if any(value is True for value in values):
            return "True"
        return (
            "False"
            if all(value is False for value in values)
            else "Not recorded"
        )

    def _invocation(self, attempt: dict, number: int) -> str:
        request = attempt.get("input", {}).get("evidence_request", {})
        output = attempt.get("output") or {}
        attempt_id = str(attempt.get("id", f"unidentified-{number}"))
        body = _fields(
            [
                ("Attempt ID", attempt.get("id")),
                ("Target", request.get("target", "Not recorded")),
                ("Objective", request.get("objective", "Not recorded")),
                ("Executed", attempt.get("executed", "Not recorded")),
                ("Outcome", attempt.get("outcome", "Not recorded")),
                (
                    "Budget reached",
                    _budget_label(
                        budget_reached(attempt, self.feedback.get(attempt_id))
                    ),
                ),
                ("Recheck reason", attempt.get("recheck_reason")),
            ]
        )
        gap_id = attempt.get("gap_id")
        if gap_id is not None:
            body += "<p>Gap: " + self._link("gap", str(gap_id)) + "</p>"
        if attempt.get("error"):
            body += _paragraph(attempt["error"], "error")
        body += "<h4>Findings</h4>" + _paragraph(
            output.get("response_message") or "Not recorded."
        )
        body += "<h4>Limitations</h4>" + _recorded_list(
            output.get("limitations")
        )
        body += "<h4>Evidence</h4>"
        body += _paragraph(
            "E1, E2, etc. in these findings refer to this invocation's "
            "evidence list.",
            "muted",
        )
        evidence = output.get("new_evidence_list")
        if isinstance(evidence, list):
            body += "".join(
                self._evidence_item(
                    item, f"E{index + 1} · invocation-local evidence"
                )
                for index, item in enumerate(evidence)
                if isinstance(item, dict)
            ) or _paragraph("No new evidence recorded.", "muted")
        else:
            body += _paragraph("Not recorded.", "muted")
        name = INSPECTORS.get(
            attempt.get("inspector"), str(attempt.get("inspector", "Unknown"))
        )
        kind = "Invocation" if attempt.get("executed") is True else "Request"
        title = f"{name} · {kind} {number}"
        return _details(
            title, body, anchor=self._occurrence("attempt", attempt_id)
        )

    def _hypotheses(self) -> str:
        body = "<h3>Hypotheses</h3>"
        if "hypotheses" not in self.state:
            body += _paragraph("Not included in input.", "muted")
        elif not self.hypotheses:
            body += _paragraph("No hypotheses recorded.", "muted")
        else:
            counts = {
                status: sum(
                    item.get("status") == status
                    for item in self.hypotheses.values()
                )
                for status in ("favored", "possible", "rejected")
            }
            body += _paragraph(
                " · ".join(
                    f"{count} {status}" for status, count in counts.items()
                ),
                "muted",
            )
        linked = set()
        for item_id, hypothesis in self.hypotheses.items():
            status = str(hypothesis.get("status", "Not recorded"))
            category = hypothesis.get("root_cause_type", "Not recorded")
            claim = hypothesis.get("claim", "No claim recorded")
            badge_class = status if status in ("favored", "rejected") else ""
            detail = (
                f'<span class="badge {badge_class}">{_text(status)}</span>'
                f'<span class="badge">{_text(category)}</span>'
                + _fields([("Recorded ID", item_id)])
            )
            detail += self._reasons(hypothesis, "supports")
            detail += self._reasons(hypothesis, "contradicts")
            detail += "<h4>Linked gaps</h4>"
            gap_ids = hypothesis.get("gap_ids", [])
            linked.update(str(value) for value in gap_ids)
            detail += "".join(self._gap(str(value)) for value in gap_ids)
            if not gap_ids:
                detail += _paragraph("No linked gaps recorded.", "muted")
            body += _details(
                f"{self._label('hypothesis', item_id)} — {claim}",
                detail,
                expanded=status == "favored",
                anchor=self._occurrence("hypothesis", item_id),
            )
        unassigned = [
            item_id for item_id in self.gaps if item_id not in linked
        ]
        if unassigned:
            body += _details(
                "Unassigned questions",
                "".join(self._gap(item_id) for item_id in unassigned),
            )
        return body

    def _reasons(self, owner: dict, stance: str) -> str:
        title = (
            "Supporting reasons"
            if stance == "supports"
            else "Opposing reasons"
        )
        body = f"<h4>{title}</h4>"
        if owner.get("reasons") is None:
            return body + _paragraph("Not included in input.", "muted")
        reasons = [
            item
            for item in owner.get("reasons", [])
            if item.get("stance") == stance
        ]
        if not reasons:
            return body + _paragraph("None recorded.", "muted")
        for reason in reasons:
            facts = "".join(
                self._fact(str(item_id))
                for item_id in reason.get("fact_ids", [])
            )
            body += _details(
                str(reason.get("explanation", "No explanation recorded")),
                facts,
            )
        return body

    def _fact(self, item_id: str) -> str:
        fact = self.facts.get(item_id)
        if fact is None:
            return _paragraph(f"Missing referenced fact: {item_id}", "notice")
        evidence = "".join(
            self._evidence(str(value))
            for value in fact.get("evidence_ids", [])
        )
        statement = fact.get("statement", "No statement recorded")
        return _details(
            f"{self._label('fact', item_id)} — {statement}",
            _fields([("Recorded ID", item_id)]) + evidence,
            anchor=self._occurrence("fact", item_id),
        )

    def _evidence(self, item_id: str) -> str:
        item = self.evidence.get(item_id)
        if item is None:
            return _paragraph(
                f"Missing referenced evidence: {item_id}", "notice"
            )
        return self._evidence_item(
            item, self._label("evidence", item_id), item_id
        )

    def _evidence_item(
        self, item: dict, label: str, item_id: str | None = None
    ) -> str:
        item_id = item_id or str(item.get("id", label))
        source = item.get("source")
        body = _fields(
            [
                ("Recorded ID", item.get("id", item_id)),
                ("Type", item.get("evidence_type", "Not recorded")),
            ]
        )
        body += _paragraph(
            item.get("content")
            if item.get("content") is not None
            else "Content not recorded."
        )
        body += _details("Source details", self._source(source))
        return _details(
            label, body, anchor=self._occurrence("evidence", item_id)
        )

    def _source(self, source: Any) -> str:
        if not isinstance(source, dict):
            return _paragraph(
                source if source is not None else "Not recorded."
            )
        rows = []
        for key, value in source.items():
            if isinstance(value, (list, dict)):
                serialized = json.dumps(value, ensure_ascii=False, indent=2)
                rendered = f"<pre>{_text(serialized)}</pre>"
            elif _external_url(value):
                rendered = (
                    f'<a href="{_text(value)}" target="_blank" '
                    f'rel="noopener noreferrer">{_text(value)}</a>'
                )
            else:
                rendered = _text(value)
            rows.append([_text(key.replace("_", " ")), rendered])
        return _table(["Field", "Recorded value"], rows)

    def _gap(self, item_id: str) -> str:
        gap = self.gaps.get(item_id)
        if gap is None:
            return _paragraph(f"Missing referenced gap: {item_id}", "notice")
        body = _fields(
            [
                ("Recorded ID", item_id),
                ("Status", gap.get("status", "Not recorded")),
                ("Priority", gap.get("rank")),
                ("Impact", gap.get("impact")),
                ("Blocking reason", gap.get("blocked_reason")),
            ]
        )
        dependencies = gap.get("depends_on_gap_ids", [])
        if dependencies:
            body += (
                "<p>Blocked by / dependencies: "
                + ", ".join(
                    self._link("gap", str(value)) for value in dependencies
                )
                + "</p>"
            )
        for key, label in (
            ("resolving_fact_ids", "Resolved by"),
            ("related_fact_ids", "Related facts"),
        ):
            ids = gap.get(key, [])
            if ids:
                body += f"<h4>{label}</h4>" + "".join(
                    self._fact(str(value)) for value in ids
                )
        limitations = self.diagnosis.get("limitations", [])
        for limitation in limitations if isinstance(limitations, list) else []:
            if (
                isinstance(limitation, dict)
                and str(limitation.get("gap_id")) == item_id
            ):
                body += (
                    "<h4>Conclusion limitation</h4>"
                    + self._structured_limitations([limitation])
                )
        body += "<h4>Inspections</h4>"
        attempts = [
            item
            for item in self.attempts
            if str(item.get("gap_id")) == item_id
        ]
        body += "".join(
            self._invocation(item, index + 1)
            for index, item in enumerate(attempts)
        )
        if not attempts:
            body += _paragraph(
                "No inspections recorded for this gap."
                if self.history_recorded
                else "Inspection history not included in input.",
                "muted",
            )
        question = gap.get("question", "No question recorded")
        status = gap.get("status", "Not recorded")
        return _details(
            f"{self._label('gap', item_id)} — {question} · {status}",
            body,
            anchor=self._occurrence("gap", item_id),
        )

    def _evaluation(self) -> str:
        if self.case.evaluation is None:
            body = _paragraph(
                "Evaluation comparison not included in input.", "muted"
            )
        else:
            body = _fields([("Model category", self.diagnosis.get("type"))])
            assessments = self.case.evaluation.get("assessments", [])
            rows = []
            for item in assessments if isinstance(assessments, list) else []:
                if not isinstance(item, dict):
                    continue
                expectation = item.get("expectation")
                feedback = item.get("feedback")
                value = expectation if expectation is not None else feedback
                if isinstance(value, dict):
                    value = value.get(
                        "value", value.get("serialized_value", value)
                    )
                    if isinstance(value, dict) and "value" in value:
                        value = decode_object(value["value"])
                if isinstance(value, (dict, list)):
                    value = json.dumps(value, ensure_ascii=False, indent=2)
                rows.append(
                    [
                        _text(
                            item.get("assessment_name", "Unnamed assessment")
                        ),
                        "Expected" if expectation is not None else "Feedback",
                        _paragraph(value),
                        _paragraph(item.get("rationale", "")),
                    ]
                )
            if rows:
                body += _table(
                    ["Assessment", "Kind", "Recorded value", "Rationale"], rows
                )
            for key in ("expectations", "scores"):
                if key in self.case.evaluation:
                    body += f"<h4>{key.capitalize()}</h4>"
                    serialized = json.dumps(
                        self.case.evaluation[key],
                        ensure_ascii=False,
                        indent=2,
                    )
                    body += f"<pre>{_text(serialized)}</pre>"
        return _details("Evaluation comparison", body)

    def _source_run(self) -> str:
        body = _fields(
            [
                ("Evaluation run", self.case.metadata.get("run_id")),
                ("Run name", self.case.metadata.get("run_name")),
                ("Trace", self.case.metadata.get("trace_id")),
            ]
        )
        url = self.case.metadata.get("run_url")
        if _external_url(url):
            body += (
                f'<p><a href="{_text(url)}" target="_blank" '
                'rel="noopener noreferrer">'
                "Open original evaluation run ↗</a></p>"
            )
        return "<h3>Source run</h3>" + (
            body if body != "<dl></dl>" else _paragraph("JSON input.", "muted")
        )
