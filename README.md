# AI-RCA

AI-assisted root cause analysis for failed Ranorex end-to-end regression tests.
For each failed test case, an investigation graph turns the report into facts,
weighs competing hypotheses, gathers more evidence where a gap matters most, and
returns a classified root cause with a confidence score, the facts and evidence
behind it, and the questions it could not answer.

## Workflow

<figure style="text-align: center;">
  <img src="docs/workflow.png" alt="Investigation workflow" width="40%" />
  <figcaption>Investigation loop (source: <a href="docs/workflow.mmd">docs/workflow.mmd</a>).</figcaption>
</figure>

Each pass extracts facts from new evidence, revises hypotheses, and picks the
most useful unanswered question (a *gap*) to investigate. The loop ends when no
answerable gap remains or the evidence-turn budget is spent; the finalize step
then writes the conclusion.

Evidence comes from four inspectors: the report (logs, stack traces,
metadata), screenshots, the test code repository, and Azure DevOps work
items. Each is used only when it is configured.

## Quick start

```powershell
git clone <your-repo-url> ai-rca
cd ai-rca
uv sync
Copy-Item .env.example .env   # fill in the Azure OpenAI values at minimum
just run-mock --report-xml "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" --context-key shop_demo --testcase "Checkout_Total"
```

This installs only what investigations need. For prerequisites, optional
extras (tracing, datasets and evaluation), and every `.env` and
`configs/` setting, see the [setup guide](docs/setup.md).

## Mock data

`mock/` contains a sample application, ShopDemo, so the project runs without
a real Azure DevOps organization:

- `mock/report/`: a Ranorex report with one passed and three failed test
  cases, their screenshots, and audited dataset records.
- `mock/azure_dev_ops/`: work items and a small test repository, served by
  `scripts/mock_azure_dev_ops.py` in place of the Azure DevOps MCP server.

| Test case | Expected root cause |
| --- | --- |
| `Checkout_Total` | Application bug: wrong order total (work item 1002) |
| `Login_Success` | Evolution: sign-in button renamed (work item 1001) |
| `Add_To_Cart` | Environment: cart service unreachable (work item 1003) |

## Usage

| Command | What it does |
| --- | --- |
| `just run` | Investigate failed test cases in a Ranorex report. |
| `just run-mock` | Same as `run`, with Azure DevOps served from the mock data in `mock/`. |
| `just generate-mock-data` | Rebuild the mock report, screenshots, dataset records, and work items. |
| `just parse` | Convert a Ranorex XML report to JSON. |
| `just make-report` | Render an HTML investigation report from saved results or a Databricks run. |
| `just make-dataset-record` | Create evaluation records to label from a report. |
| `just upload-dataset-record`, `just upload-dataset-record-index` | Upload records to a Databricks evaluation dataset. |
| `just eval-graph` | Evaluate the graph against an audited dataset. |

Every command can also be run as a Python module. For arguments, defaults,
and examples of both forms, see [docs/commands.md](docs/commands.md).

```powershell
just --list            # available recipes
just --usage run       # arguments and defaults for one recipe
```

## Confidence score

Confidence measures how strongly the evidence establishes the **underlying
cause**, not how plausible the explanation sounds. The model assigns the score
in the final step; the code enforces the limits below.

### Scoring criteria

- **≥ 0.75**: the evidence establishes the failure mechanism, supports one
  hypothesis through facts and a supporting reason, rules out realistic
  alternatives, and includes the essential artifacts.
- **Capped below 0.75**, whatever else is found:
  - realistic alternatives remain, or the cause is inferred from timing only;
  - an essential artifact is missing;
  - the explanation rests on a common failure pattern;
  - only the symptom is evidenced (lowest cap).
- **0**: no facts are established.

A favored hypothesis alone is not enough for 0.75. Repeated observations of the
same event count as one source of support. The exact caps are set in
`FINALIZE_ROOT_CAUSE_PROMPT` in
[`finalize_root_cause_node.py`](src/graphs/nodes/finalize_root_cause_node.py).

### Classification

- **≥ 0.75**: classified; the result names the root-cause type of the
  selected hypothesis.
- **< 0.75**: `UNKNOWN`; the report explains the leading possibilities and
  what prevented a conclusion.

The classification threshold and the zero rule are validated in code (a
violating score triggers a correction retry); the caps are instructions to the
model.

Read the score together with `limitations` and `inspection_coverage`: a low
score with a `not_inspected` source means that source was never searched, not
that it holds nothing relevant.

## Implementation

| Module | Path | Responsibility |
| --- | --- | --- |
| Parser | `src/parser/` | Turns Ranorex XML / `.rxlog.data` into typed report models; nothing downstream reads raw XML. |
| Resources | `src/resources/` | Read access to the report and Azure DevOps. Work-item reads are scoped to the configured project, area, and release. |
| Graph | `src/graphs/` | The investigation loop: one node per step in `nodes/`; `runner.py` prepares resources and inspectors and owns the MCP lifetime. |
| Agents | `src/llms/agents/` | The evidence finder chooses which inspector can answer the selected gap; each inspector returns evidence with its source. |
| Data models | `src/data_models/` | Evidence, reasoning (facts, hypotheses, gaps), and the final diagnosis: the contract between nodes and reports. |
| Reporting | `src/reporting/` | Renders results as standalone HTML. |
| Configuration | `src/config.py`, `configs/` | Immutable, validated settings; see the [setup guide](docs/setup.md). |
| Evaluation | `evals/` | MLflow datasets and scorers; runs the graph over labeled records. |
