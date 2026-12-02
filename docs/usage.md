# Usage

For every option of every command, see [commands](commands.md).

Run commands from the repository root. Each just recipe is a thin `uv run`
wrapper around a module in `scripts/` or `evals/`; the [justfile](../justfile)
shows the mapping. For arguments and defaults, ask the tool rather than this
page:

```powershell
just --usage <recipe>
uv run python -m scripts.run_graph --help
```

## Investigate a report

```powershell
just run-mock --report-xml "mock/report/ShopDemo_Test_20260105_090000/ShopDemo_Test_20260105_090000.rxlog.data" --context-key shop_demo --testcase "Checkout_Total"
just make-report --in output/result.json --out output/investigation_report.html
```

- `--testcase` is an exact, case-sensitive name. Omit it to investigate every
  failed case, in parallel up to `--max-concurrency`.
- The budget options trade cost for depth: `--evidence-turn-budget` limits loop
  passes, and the model-call options limit work inside each pass.
- `make-report` treats an input that is an `https://` URL or a 32-character hex
  ID as a Databricks run; anything else is a local JSON file.

## Build and evaluate a dataset

1. **Create records.** `just make-dataset-record` writes one record per failed
   test case from `templates/dataset_template.json`, tagged `PENDING`.
2. **Label them.** Fill in the expected root cause and evidence, then set
   `tags.status` to `AUDITED`. The root-cause type in `tags` and in
   `expectations` must match.
3. **Upload.** `just upload-dataset-record-index --key <key>` uses the
   destination in `configs/dataset_index.yaml`; `just upload-dataset-record`
   takes an explicit one. `--create` needs an experiment path. `--name` and
   `--id` upload a single record and are mutually exclusive.
4. **Evaluate.** `just eval-graph --context-key <key>` runs the graph over the
   audited records and scores them in MLflow. `--allow-pending` includes
   pending records. `--checkpoint-dir` saves completed evaluations so an
   interrupted run can resume; it cannot be combined with `--run-name`.

Configuration for both workflows is described in the [setup guide](setup.md).
