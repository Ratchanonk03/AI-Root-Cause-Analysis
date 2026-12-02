set windows-shell := ["powershell.exe", "-NoProfile", "-Command"]

# Run graph: --report-xml FILE [--context-key KEY] [--testcase NAME] [--max-concurrency N] [--evidence-turn-budget N] [--max-model-calls N] [--inspector-max-model-calls N] [--max-retries N] [--recursion-limit N]
[arg("report_xml", long="report-xml", help="Path to a Ranorex XML report.")]
[arg("context_key", long="context-key", help="Application context from agent_contexts.yaml; omit to run without Azure DevOps and code inspection.")]
[arg("testcase", long="testcase", help="Exact test-case name; omit or pass an empty string to investigate all failed cases.")]
[arg("max_concurrency", long="max-concurrency", help="Maximum concurrent investigations. Default: 3; minimum: 1.")]
[arg("evidence_turn_budget", long="evidence-turn-budget", help="Evidence-gathering turns. Default: 3; minimum: 0.")]
[arg("max_model_calls", long="max-model-calls", help="Evidence-finder calls per turn. Default: 2; minimum: 1.")]
[arg("inspector_max_model_calls", long="inspector-max-model-calls", help="Calls per inspector per turn. Default: 6; minimum: 1.")]
[arg("max_retries", long="max-retries", help="Additional reasoning correction attempts. Default: 3; minimum: 0.")]
[arg("recursion_limit", long="recursion-limit", help="Maximum graph steps. Default: 100; minimum: 1.")]
run report_xml context_key="" testcase="" max_concurrency="3" evidence_turn_budget="3" max_model_calls="2" inspector_max_model_calls="6" max_retries="3" recursion_limit="100":
    uv run python -X utf8 -m scripts.run_graph --report-xml {{quote(report_xml)}} {{if context_key != "" { "--context-key " + quote(context_key) } else { "" }}} --testcase={{quote(replace(testcase, '"', '\"'))}} --max-concurrency {{quote(max_concurrency)}} --evidence-turn-budget {{quote(evidence_turn_budget)}} --max-model-calls {{quote(max_model_calls)}} --inspector-max-model-calls {{quote(inspector_max_model_calls)}} --max-retries {{quote(max_retries)}} --recursion-limit {{quote(recursion_limit)}}

# Run graph with mock Azure DevOps data: same options as run, plus [--mock-data DIR]
[arg("report_xml", long="report-xml", help="Path to a Ranorex XML report.")]
[arg("mock_data", long="mock-data", help="Mock Azure DevOps directory. Default: mock/azure_dev_ops.")]
[arg("context_key", long="context-key", help="Application context from agent_contexts.yaml; omit to run without Azure DevOps and code inspection.")]
[arg("testcase", long="testcase", help="Exact test-case name; omit or pass an empty string to investigate all failed cases.")]
[arg("max_concurrency", long="max-concurrency", help="Maximum concurrent investigations. Default: 3; minimum: 1.")]
[arg("evidence_turn_budget", long="evidence-turn-budget", help="Evidence-gathering turns. Default: 3; minimum: 0.")]
[arg("max_model_calls", long="max-model-calls", help="Evidence-finder calls per turn. Default: 2; minimum: 1.")]
[arg("inspector_max_model_calls", long="inspector-max-model-calls", help="Calls per inspector per turn. Default: 6; minimum: 1.")]
[arg("max_retries", long="max-retries", help="Additional reasoning correction attempts. Default: 3; minimum: 0.")]
[arg("recursion_limit", long="recursion-limit", help="Maximum graph steps. Default: 100; minimum: 1.")]
run-mock report_xml mock_data="mock/azure_dev_ops" context_key="" testcase="" max_concurrency="3" evidence_turn_budget="3" max_model_calls="2" inspector_max_model_calls="6" max_retries="3" recursion_limit="100":
    uv run python -X utf8 -m scripts.run_graph_mock --mock-data {{quote(mock_data)}} --report-xml {{quote(report_xml)}} {{if context_key != "" { "--context-key " + quote(context_key) } else { "" }}} --testcase={{quote(replace(testcase, '"', '\"'))}} --max-concurrency {{quote(max_concurrency)}} --evidence-turn-budget {{quote(evidence_turn_budget)}} --max-model-calls {{quote(max_model_calls)}} --inspector-max-model-calls {{quote(inspector_max_model_calls)}} --max-retries {{quote(max_retries)}} --recursion-limit {{quote(recursion_limit)}}

# Regenerate mock report, screenshots, dataset records, and work items: [--mock-dir DIR]
[arg("mock_dir", long="mock-dir", help="Mock data root. Default: mock.")]
generate-mock-data mock_dir="mock":
    uv run python -X utf8 -m scripts.generate_mock_data --mock-dir {{quote(mock_dir)}}

# Parse report: --in/-i FILE [--out/-o FILE]
[arg("input", long="in", short="i", help="Path to a Ranorex XML report.")]
[arg("out", long="out", short="o", help="Save JSON to a new file; omit to print to stdout.")]
parse input out="":
    uv run python -X utf8 -m scripts.parse_report --in {{quote(input)}} {{if out != "" { "--out " + quote(out) } else { "" }}}

# Generate an analysis report from JSON or a Databricks run.
[arg("input", long="in", short="i", help="Path to the input JSON file or Databricks run ID.")]
[arg("output", long="out", short="o", help="Path to the output analysis report file.")]
make-report input output:
    uv run python -X utf8 -m scripts.generate_investigation_report {{if input =~ '^(https://|[0-9a-fA-F]{32}$)' { "--databricks-run" } else { "--json" }}} {{quote(input)}} --out {{quote(output)}}

# Evaluate graph predictions against an MLflow dataset.
[arg("context_key", long="context-key", short="k", help="Application context key for the agent.")]
[arg("max_concurrency", long="max-concurrency", help="Concurrent evaluations. Default: 3.")]
[arg("code_inspector", long="code-inspector", value="--code-inspector", help="Enable the code inspector.")]
[arg("evidence_turn_budget", long="evidence-turn-budget", help="Evidence turns; defaults to 3.")]
[arg("max_retries", long="max-retries", help="Reasoning correction retries.")]
[arg("max_model_calls", long="max-model-calls", help="Evidence-finder calls per turn.")]
[arg("inspector_max_model_calls", long="inspector-max-model-calls", help="Calls per inspector per turn.")]
[arg("recursion_limit", long="recursion-limit", help="Maximum graph steps.")]
[arg("index", long="index", short="I", help="Dataset index YAML path.")]
[arg("checkpoint_dir", long="checkpoint-dir", help="Save and reuse completed evaluations.")]
[arg("timeout", long="timeout", help="Prediction timeout in seconds.")]
[arg("dataset", long="dataset", short="d", help="Override dataset name.")]
[arg("lookup_path", long="lookup-path", help="Override report lookup directory.")]
[arg("experiment", long="experiment", short="e", help="Override MLflow experiment path.")]
[arg("allow_pending", long="allow-pending", value="--allow-pending", help="Include pending evaluations.")]
[arg("run_name", long="run-name", help="Run name; incompatible with --checkpoint-dir.")]
[arg("record_id", long="record-id", help="Evaluate only these records; separate IDs with commas.")]
eval-graph context_key max_concurrency="3" code_inspector="" evidence_turn_budget="" max_retries="3" max_model_calls="2" inspector_max_model_calls="6" recursion_limit="100" index="" checkpoint_dir="" timeout="1200" dataset="" lookup_path="" experiment="" allow_pending="" run_name="" record_id="":
    uv run python -X utf8 -m evals.llm.eval_graph \
        --context-key {{quote(context_key)}} \
        --max-concurrency {{quote(max_concurrency)}} \
        {{code_inspector}} \
        --evidence-turn-budget={{quote(evidence_turn_budget)}} \
        --max-retries {{quote(max_retries)}} \
        --max-model-calls {{quote(max_model_calls)}} \
        --inspector-max-model-calls {{quote(inspector_max_model_calls)}} \
        --recursion-limit {{quote(recursion_limit)}} \
        --index={{quote(index)}} \
        --checkpoint-dir={{quote(checkpoint_dir)}} \
        --timeout {{quote(timeout)}} \
        --dataset={{quote(dataset)}} \
        --lookup-path={{quote(lookup_path)}} \
        --experiment={{quote(experiment)}} \
        {{allow_pending}} \
        --run-name={{quote(run_name)}} \
        --record-id={{quote(record_id)}}

stay-awake:
    & (Join-Path (scoop prefix powertoys) 'PowerToys.Awake.exe') --display-on true

# Make dataset record using template: -a APP -i FILE -v APP_VERSION -o FILE
[arg("app", long="app", short="a", help="The name of the app for which to create the dataset record.")]
[arg("template", long="template", short="t", help="The template file to be used for creating the dataset record. Defaults to 'templates/dataset_template.json' if not specified.")]
[arg("input", long="in", short="i", help="The report file to be used for creating the dataset record. Accepts a JSON or .rxlog.data")]
[arg("app_version", long="app-version", short="v", help="The version of the app for which to create the dataset record.")]
[arg("output", long="out", short="o", help="The file where the generated dataset record will be saved.")]
make-dataset-record app template="templates/dataset_template.json" input app_version output:
    uv run python -X utf8 -m scripts.make_dataset_record --in {{quote(input)}} --out {{quote(output)}} --app {{quote(app)}} --app-version {{quote(app_version)}} --template {{quote(template)}}

# Upload records using an explicit dataset destination.
[group('upload-dataset-record')]
[arg("create", long="create", short="c", value="--create", help="Create the dataset first; needs an existing experiment.")]
[arg("records", long="records", short="r", help="Dataset-records JSON file.")]
[arg("dataset", long="dataset", short="d", help="Full Unity Catalog dataset name.")]
[arg("experiment", long="experiment", short="e", help="Existing experiment path; required with --create.")]
[arg("name", long="name", short="n", help="Select one record by exact test-case name.")]
[arg("id", long="id", help="Select one record by test-case UUID.")]
upload-dataset-record records dataset experiment="" create="" name="" id="":
    uv run python -X utf8 -m scripts.upload_dataset {{create}} --records {{quote(records)}} --dataset {{quote(dataset)}} {{if experiment != "" { "--experiment " + quote(experiment) } else if create != "" { error("--experiment is required with --create") } else { "" }}} {{if name != "" { if id != "" { error("Use either --name or --id, not both") } else { "--name " + quote(name) } } else { "" }}} {{if id != "" { "--id " + quote(id) } else { "" }}}


# Upload records using defaults from a YAML entry.
[group('upload-dataset-record')]
[arg("create", long="create", short="c", value="--create", help="Create the dataset first; needs an existing experiment.")]
[arg("key", long="key", short="k", help="Section key in the YAML index.")]
[arg("index", long="index", short="I", help="YAML index file.")]
[arg("records", long="records", short="r", help="Override the configured records file.")]
[arg("name", long="name", short="n", help="Select one record by exact test-case name.")]
[arg("id", long="id", help="Select one record by test-case UUID.")]
upload-dataset-record-index key index="configs/dataset_index.yaml" records="" create="" name="" id="":
    uv run python -X utf8 -m scripts.upload_dataset {{create}} --index {{quote(index)}} --key {{quote(key)}} {{if records != "" { "--records " + quote(records) } else { "" }}} {{if name != "" { if id != "" { error("Use either --name or --id, not both") } else { "--name " + quote(name) } } else { "" }}} {{if id != "" { "--id " + quote(id) } else { "" }}}
