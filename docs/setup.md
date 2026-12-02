# Setup

## Prerequisites

- Python 3.12
- [uv](https://docs.astral.sh/uv/) (recommended) or `pip`
- [just](https://github.com/casey/just) 1.59 or later, to use the recipes
- Node.js (`npx`) and Azure CLI, for the Azure DevOps and code inspectors
  against a real organization (not needed for `just run-mock`)

## Installation

### Clone the repository

```powershell
git clone <your-repo-url> ai-rca
cd ai-rca
```

### Create the environment

With uv, which creates `.venv` and installs the dev tools (pytest):

```powershell
uv sync
```

With pip:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -e .
python -m pip install pytest pytest-mock   # only to run tests
```

### Optional extras

The base install runs investigations. Add extras for the rest:

| Extra        | Adds                                           | Needed for                                                                                       |
| ------------ | ---------------------------------------------- | ------------------------------------------------------------------------------------------------ |
| (none)       |                                                | Investigating, parsing, creating dataset records, rendering HTML reports from saved results      |
| `tracing`    | MLflow                                         | Tracing investigations to a local or self-hosted MLflow                                          |
| `databricks` | MLflow with Databricks support, Databricks SDK | Databricks tracing, dataset upload, evaluation, reports from Databricks runs, and the unit tests |

```powershell
uv sync --extra databricks                 # one extra
uv sync --all-extras                       # everything, for development
python -m pip install -e ".[databricks]"   # with pip
```

## Configuration

### Environment (`.env`)

Copy `.env.example` to `.env` and fill in what your use needs; the scripts load
`.env` from the repository root.

#### Azure OpenAI

Required for anything that runs the graph. `src/llms/base_model.py` reads these
at import time, so `.env` must be loaded before graph modules are imported (the
scripts do this; your own code must do it first).

| Variable              | Required | Value                      |
| --------------------- | -------- | -------------------------- |
| `AZURE_API_KEY`     | Yes      | Azure OpenAI API key.      |
| `AZURE_API_BASE`    | Yes      | Azure OpenAI endpoint URL. |
| `AZURE_API_VERSION` | Yes      | Azure OpenAI API version.  |

#### Tracing (optional)

Investigations run without MLflow. Tracing is off unless you opt in. When it is
on, every setting below is checked at startup: a missing variable, package,
credential, or experiment stops the run before it begins.

| Variable                   | Required     | Value                                                                                                        |
| -------------------------- | ------------ | ------------------------------------------------------------------------------------------------------------ |
| `AI_RCA_ENABLE_TRACING`  | No           | `true` or `false` (default).   |
| `MLFLOW_TRACKING_URI`    | When tracing | Where traces go: `databricks`, a server such as `http://localhost:5000`, or a local path such as `./mlruns`. |
| `MLFLOW_EXPERIMENT_NAME` | When tracing | Experiment that receives traces, such as `/Shared/ai_rca_project/runs` on Databricks.                       |

Install `.[tracing]` for a local or self-hosted MLflow, or `.[databricks]` when
`MLFLOW_TRACKING_URI=databricks`.

#### Databricks and MLflow (optional)

Required for Databricks tracing, dataset upload, evaluation, and `make-report`
from a Databricks run; install with `.[databricks]`. Not needed for `just run`
or `just parse`. Authenticate with a personal access token or a service
principal.

| Variable                                    | Required               | Value                                                                                   |
| ------------------------------------------- | ---------------------- | --------------------------------------------------------------------------------------- |
| `DATABRICKS_HOST`                         | Yes                    | Workspace URL. The Python report script also accepts `--host`.                      |
| `DATABRICKS_TOKEN`                        | if use token auth             | Personal access token for the workspace.                                                |
| `DATABRICKS_CLIENT_ID`                    | if use service principal auth | Service principal application ID.                                                       |
| `DATABRICKS_CLIENT_SECRET`                | if use service principal auth | Service principal OAuth secret.                                                         |
| `MLFLOW_REGISTRY_URI`                     | Yes                    | `databricks-uc`: use Unity Catalog.                                                   |
| `DATABRICKS_CATALOG_NAME`                 | No                     | Catalog used when a dataset name is just `<table>`.                                    |
| `DATABRICKS_SCHEMA_NAME`                  | No                     | Schema used when a dataset name is just `<table>`.                                     |
| `DATABRICKS_DATASET_TABLE_NAME`           | No                     | Evaluation dataset used when neither `--dataset` nor the dataset index sets one.      |
| `MLFLOW_ENABLE_ASYNC_TRACE_LOGGING`       | No                     | Keep `False`; async logging breaks trace formatting.                                  |
| `MLFLOW_GENAI_EVAL_SKIP_TRACE_VALIDATION` | No                     | `true` skips slow trace validation during evaluation.                                 |
| `MLFLOW_DISABLE_TELEMETRY`                | No                     | `true` disables MLflow telemetry.                                                     |

#### Azure DevOps

Used by the Azure DevOps and code inspectors. The organization and project come
from the selected application context (`configs/agent_contexts.yaml`).
Authentication defaults to the Azure CLI session (`az login`), which needs no
variables here.

| Variable                      | Required             | Value                                                       |
| ----------------------------- | -------------------- | ----------------------------------------------------------- |
| `ADO_MCP_AUTH_TOKEN`        | With `envvar` auth | Bearer token for the Azure DevOps MCP server.               |
| `PERSONAL_ACCESS_TOKEN`     | With `pat` auth    | Azure DevOps personal access token.                         |

#### Tuning

| Variable                | Required | Value                                                 |
| ----------------------- | -------- | ----------------------------------------------------- |
| `MAX_SEARCH_ATTEMPTS` | No       | Log searches per report-inspector run. Defaults to 3. |

#### Testing and evaluation

| Variable             | Required | Value                                                                            |
| -------------------- | -------- | -------------------------------------------------------------------------------- |
| `LOOKUP_TEST_PATH` | No       | Fallback report directory during evaluation (see the report lookup order below). |

### Application contexts (`configs/agent_contexts.yaml`)

Each top-level key is a *context key*, passed as `--context-key` and matched
case-insensitively. An entry scopes an investigation to one application
release. Relative paths resolve from the repository root, and unknown fields
are rejected.

```yaml
shop_demo:
  app_name: ShopDemo
  organization: example-org
  project: ShopDemo
  area_path: ShopDemo\Web
  target_version: 2.4.x
  version_field: Custom.TargetVersion
  lookup_path: mock/report
```

#### Application

| Field           | Required | Value                                                                                |
| --------------- | -------- | ------------------------------------------------------------------------------------ |
| `app_name`    | Yes      | Display name of the application under test.                                          |
| `lookup_path` | No       | Directory searched for reports and their attachments. Defaults to `ranorex_logs/`. |

#### Work items (Azure DevOps)

Work-item reads are limited to this scope.

| Field              | Required         | Value                                                                                                                            |
| ------------------ | ---------------- | -------------------------------------------------------------------------------------------------------------------------------- |
| `organization`   | Yes              | Azure DevOps organization name.                                                                                                  |
| `project`        | Yes              | Project that holds the application's work items.                                                                                 |
| `area_path`      | Yes              | Area path; items under it, including sub-areas, are in scope.                                                                    |
| `target_version` | One of these two | Release under test: an exact version (`2.4.1`) or a family ending in `.x` (`2.4.x`). Compared against `version_field`. |
| `iteration_path` | One of these two | Exact iteration path of the release.                                                                                             |
| `version_field`  | No               | Reference name of the work-item field that holds the target version. Defaults to `Custom.TargetVersion`.            |

Set `target_version`, `iteration_path`, or both.

#### Repository (code inspector)

Optional. Add all required fields to make the code inspector available;
evaluation with `--code-inspector` fails without them.

| Field                   | Required | Value                                                                                  |
| ----------------------- | -------- | -------------------------------------------------------------------------------------- |
| `target_organization` | Yes      | Azure DevOps organization of the repository; must equal `organization`.              |
| `target_project`      | Yes      | Project that holds the repository.                                                     |
| `repo_path`           | Yes      | Repository name or ID.                                                                 |
| `branch`              | Yes      | Branch to inspect.                                                                     |
| `commit_hash`         | No       | Commit the tested build was made from; used as the default version when reading files. |

The schema is defined by `WorkItemConfig` and `RepositoryConfig` in
[`src/config.py`](../src/config.py).

During evaluation the report directory resolves in this order: `--lookup-path`,
the context's `lookup_path`, `LOOKUP_TEST_PATH`, then `ranorex_logs/`.

### Dataset index (`configs/dataset_index.yaml`)

Each top-level key binds an application to its dataset locations, so dataset
upload (`just upload-dataset-record-index --key`) and evaluation
(`just eval-graph --context-key`) can be driven by one key. Evaluation reads
this file and `agent_contexts.yaml` with the same key, so it must exist in
both. Here it is matched **exactly**, including case.

```yaml
shop_demo:
  records_path: mock/report/dataset_records.json
  dataset_name: <catalog>.<schema>.<table>
  experiment_path: /Shared/ai_rca_project/main_workflow
```

| Field                | Required | Value                                                                                                                                                          |
| -------------------- | -------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `records_path`     | Yes      | Local JSON file of dataset records produced by `just make-dataset-record`. Relative to the repository root.                                                  |
| `dataset_name`     | Yes      | MLflow evaluation dataset in Unity Catalog: `<catalog>.<schema>.<table>`, or just `<table>` if `DATABRICKS_CATALOG_NAME` and `DATABRICKS_SCHEMA_NAME` are configured. |
| `experiment_path`  | Yes      | Existing MLflow experiment, such as `/Shared/...`. Evaluation runs log here; upload uses it when creating a dataset.                                         |
| `reports_path`     | No       | Directory of the source reports. Validated but not currently read; evaluation finds reports through the context's `lookup_path`.                             |

Command-line options override these values. The schema is defined by
`DatasetConfig` in [`src/config.py`](../src/config.py).
