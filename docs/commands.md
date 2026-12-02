# Commands

Run every command from the repository root. Each `just` recipe is a thin
`uv run` wrapper around a Python module; both take the same options unless a
section splits them into **Shared**, **just**, and **Python** tables.
`just --usage <recipe>` and `python -m <module> --help` print the live argument
list. For what each command needs installed and
configured, see [setup](setup.md). Prefix Python commands with `uv run` if the
virtual environment is not activated.
Every command exits with 0 on success and 1 on failure.

| Command | just | Python |
| --- | --- | --- |
| [run](#run) | `just run` | `python -m scripts.run_graph` |
| [run-mock](#run-mock) | `just run-mock` | `python -m scripts.run_graph_mock` |
| [generate-mock-data](#generate-mock-data) | `just generate-mock-data` | `python -m scripts.generate_mock_data` |
| [parse](#parse) | `just parse` | `python -m scripts.parse_report` |
| [make-report](#make-report) | `just make-report` | `python -m scripts.generate_investigation_report` |
| [make-dataset-record](#make-dataset-record) | `just make-dataset-record` | `python -m scripts.make_dataset_record` |
| [upload-dataset-record](#upload-dataset-record) | `just upload-dataset-record`, `just upload-dataset-record-index` | `python -m scripts.upload_dataset` |
| [eval-graph](#eval-graph) | `just eval-graph` | `python -m evals.llm.eval_graph` |

## run

Investigates failed test cases in a Ranorex report and prints the diagnosis as
JSON (exit 130 on Ctrl+C).

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--report-xml` | Yes | | Ranorex XML report, usually `.rxlog.data` (`.xml` and `.rxlog` also accepted). |
| `--context-key` | No | none | Application context from `configs/agent_contexts.yaml`; omit it to run with report and image evidence only (no Azure DevOps or code inspector). |
| `--testcase` | No | all failed | Exact, case-sensitive test-case name; prints one diagnosis. Omit it to investigate every failed case and print a list of `{testcase_name, testcase_run_id, result, error}`. |
| `--max-concurrency` | No | `3` | Simultaneous investigations in batch mode (min 1). |
| `--evidence-turn-budget` | No | `3` | Evidence-gathering turns (min 0). |
| `--max-model-calls` | No | `2` | Evidence-finder model calls per turn (min 1). |
| `--inspector-max-model-calls` | No | `6` | Model calls per inspector per turn (min 1). |
| `--max-retries` | No | `3` | Extra correction attempts per reasoning step (min 0). |
| `--recursion-limit` | No | `100` | Maximum graph steps (min 1). |

**Example**

```powershell
# just
just run --report-xml "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" --testcase "Checkout_Total" > output/result.json

# Python
python -m scripts.run_graph --report-xml "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" --testcase "Checkout_Total" > output/result.json
```

## run-mock

Runs [run](#run) with Azure DevOps served from local mock data instead of the
`@azure-devops/mcp` server. It patches `graphs.runner.AzureDevOpsMCP` for the
duration of the run; work items come from `work_items.json` and the code
inspector reads the files under `repository/`. The model is still Azure OpenAI,
so the `AZURE_API_*` variables are required. Use `--context-key shop_demo` for
the bundled mock application.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--mock-data` | No | `mock/azure_dev_ops` | Directory with `work_items.json` and `repository/`. |
| all [run](#run) arguments | | | Forwarded unchanged; `--help` prints the run options. |

**Example**

```powershell
# just
just run-mock --report-xml "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" --context-key shop_demo --testcase "Checkout_Total" > output/result.json

# Python
python -m scripts.run_graph_mock --report-xml "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" --context-key shop_demo --testcase "Checkout_Total" > output/result.json
```

To use the mock from your own code, wrap the investigation in
`scripts.mock_azure_dev_ops.mock_azure_dev_ops()`:

```python
from scripts.mock_azure_dev_ops import mock_azure_dev_ops

with mock_azure_dev_ops():
    state = await execute_investigation(report_path, selector, settings=settings)
```

## generate-mock-data

Rebuilds the mock ShopDemo report, screenshots, `mock/report/dataset_records.json`,
and `mock/azure_dev_ops/work_items.json`. The mock repository files under
`mock/azure_dev_ops/repository/` are hand-written; the script reads them to
place stack-trace line numbers. It calls no model or service.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--mock-dir` | No | `mock` | Mock data root containing `azure_dev_ops/repository/`. |

**Example**

```powershell
# just
just generate-mock-data

# Python
python -m scripts.generate_mock_data
```

## parse

Converts a Ranorex XML report to the project's JSON report model, without
calling any model or service.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--in`, `-i` | Yes | | Ranorex XML report, usually `.rxlog.data`. |
| `--out`, `-o` | No | stdout | New JSON file to write; must not already exist. Omit it to print to stdout. |

**Example**

```powershell
# just
just parse -i "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" -o output/report.json

# Python
python -m scripts.parse_report -i "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" -o output/report.json
```

## make-report

Renders a standalone HTML investigation report from saved results or a
Databricks evaluation run (exit 1 if any case carries an error).

**Shared**

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--out`, `-o` | Yes | | HTML file to write; must differ from the input. |

**just**

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--in`, `-i` | Yes | | JSON file from `run`, or a Databricks run: an `https://` URL or 32-character hex run ID (detected automatically). |

**Python**

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--json` | One of the two | | JSON file from `run`. |
| `--databricks-run` | One of the two | | Databricks evaluation run URL or run ID; needs `.[databricks]`. |
| `--host` | No | `DATABRICKS_HOST` | Workspace host for a bare run ID; only with `--databricks-run`. |
| `--case-id` | No | all cases | Include only this case; repeat for several. |
| `--title` | No | `Root Cause Investigation` | Page title. |

**Example**

```powershell
# just: --in is auto-detected as a JSON file or a Databricks run
just make-report -i output/result.json -o output/investigation_report.html
just make-report -i <run-id> -o output/eval_report.html

# Python: name the source explicitly
python -m scripts.generate_investigation_report --json output/result.json -o output/investigation_report.html
python -m scripts.generate_investigation_report --databricks-run <run-id> --host https://<workspace>.azuredatabricks.net -o output/eval_report.html
```

## make-dataset-record

Creates one `PENDING` evaluation record per failed test case, ready to label.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--app`, `-a` | Yes | | Application name stored in each record. |
| `--in`, `-i` | Yes | | Report file: `.json` or `.rxlog.data`. An `.rxlog.data` input also writes the parsed `.json` next to it, which must not already exist. |
| `--app-version`, `-v` | Yes | | Application version stored in each record. |
| `--out`, `-o` | Yes | | New dataset-records JSON file; must not already exist. |
| `--template`, `-t` | No | `templates/dataset_template.json` | Record template. |

**Example**

```powershell
# just
just make-dataset-record -a ShopDemo -i "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" -v 2.4.1 -o output/dataset_records.json

# Python
python -m scripts.make_dataset_record -a ShopDemo -i "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" -v 2.4.1 -o output/dataset_records.json
```

## upload-dataset-record

Merges local records into a Databricks evaluation dataset, at an explicit
destination (`upload-dataset-record`) or one taken from the dataset index
(`upload-dataset-record-index`). The Python script backs both recipes.

**Shared**

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--create`, `-c` | No | off | Create the dataset first; needs an existing experiment. |
| `--name`, `-n` | No | all records | Upload only the record with this exact test-case name. |
| `--id` | No | all records | Upload only the record with this test-case UUID; not with `--name`. |

**just upload-dataset-record**

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--records`, `-r` | Yes | | Dataset-records JSON file; records for an existing test-case run are updated, not duplicated. |
| `--dataset`, `-d` | Yes | | Unity Catalog dataset name, `<catalog>.<schema>.<table>`, or just `<table>` if `DATABRICKS_CATALOG_NAME` and `DATABRICKS_SCHEMA_NAME` are configured. |
| `--experiment`, `-e` | With `--create` | | Existing MLflow experiment that owns the new dataset. |

**just upload-dataset-record-index**

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--key`, `-k` | Yes | | Entry in the dataset index (exact match); supplies the records, dataset, and experiment. |
| `--index`, `-I` | No | `configs/dataset_index.yaml` | Dataset index file. |
| `--records`, `-r` | No | from index | Override the records file. |

**Python**

Accepts every option above. Pass `--key` to take defaults from the index, or
`--records` and `--dataset` without it; explicit options override the index.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--key`, `-k` | Without `--records` and `--dataset` | | Entry in the dataset index (exact match). |
| `--index`, `-I` | No | `configs/dataset_index.yaml` | Dataset index file. |
| `--records`, `-r` | Without `--key` | from index | Dataset-records JSON file. |
| `--dataset`, `-d` | Without `--key` | from index | Unity Catalog dataset name, `<catalog>.<schema>.<table>`, or just `<table>` if `DATABRICKS_CATALOG_NAME` and `DATABRICKS_SCHEMA_NAME` are configured. |
| `--experiment`, `-e` | With `--create` | from index | Existing MLflow experiment that owns the new dataset. |

**Example**

```powershell
# just: explicit destination
just upload-dataset-record -r mock/report/dataset_records.json -d <catalog>.<schema>.<table> -n "Checkout_Total"

# just: destination from the dataset index
just upload-dataset-record-index -k shop_demo

# Python
python -m scripts.upload_dataset -r mock/report/dataset_records.json -d <catalog>.<schema>.<table> -n "Checkout_Total"
python -m scripts.upload_dataset -k shop_demo
```

## eval-graph

Runs the graph over audited dataset records and scores the results in MLflow
on Databricks.

| Argument | Required | Default | Description |
| --- | --- | --- | --- |
| `--context-key`, `-k` | Yes | | Key that must exist in both `configs/agent_contexts.yaml` and the dataset index. |
| `--max-concurrency` | No | `3` | Concurrent evaluations. |
| `--code-inspector` | No | off | Enable the code inspector; the context then needs repository fields. Python also accepts `--no-code-inspector`. |
| `--evidence-turn-budget` | No | `3` | Evidence-gathering turns (min 0). |
| `--max-retries` | No | `3` | Extra correction attempts per reasoning step (min 0). |
| `--max-model-calls` | No | `2` | Evidence-finder model calls per turn (min 1). |
| `--inspector-max-model-calls` | No | `6` | Model calls per inspector per turn (min 1). |
| `--recursion-limit` | No | `100` | Maximum graph steps (min 1). |
| `--index`, `-I` | No | `configs/dataset_index.yaml` | Dataset index file. |
| `--checkpoint-dir` | No | | Save finished evaluations and reuse them on restart; not with `--run-name`. |
| `--timeout` | No | `1200` | Seconds per prediction. |
| `--dataset`, `-d` | No | index, then `DATABRICKS_DATASET_TABLE_NAME` | Override the dataset. |
| `--lookup-path` | No | context, `LOOKUP_TEST_PATH`, `ranorex_logs/` | Override the report directory. |
| `--experiment`, `-e` | No | from index | Override the MLflow experiment. |
| `--allow-pending` | No | off | Also evaluate `PENDING` records. |
| `--run-name` | No | generated | MLflow run name. |
| `--record-id` | No | all eligible | Evaluate only these records; separate IDs with commas (Python also accepts the option repeated). |

**Example**

```powershell
# just
just eval-graph -k shop_demo --max-concurrency 2 --checkpoint-dir agent_workspace/eval_checkpoints/shop_demo
just eval-graph -k shop_demo --code-inspector --record-id "<record-id>,<record-id>"

# Python
python -m evals.llm.eval_graph -k shop_demo --max-concurrency 2 --checkpoint-dir agent_workspace/eval_checkpoints/shop_demo
python -m evals.llm.eval_graph -k shop_demo --code-inspector --record-id "<record-id>,<record-id>"
```
