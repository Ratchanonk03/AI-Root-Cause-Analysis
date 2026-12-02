"""Verify active entry points work without retired dependencies."""

import os
import subprocess
import sys
from pathlib import Path
from textwrap import dedent


def test_graph_entry_points_import_without_retired_dependencies():
    project_root = Path(__file__).resolve().parents[2]
    code = dedent(
        """
        import importlib
        import importlib.abc
        import sys

        blocked = (
            "rag",
            "llms.root_cause_finder",
            "evals.llm.eval_root_cause_finder",
            "langchain_qdrant",
            "qdrant_client",
            "fastembed",
        )

        class RetiredImportBlocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if any(
                    fullname == name or fullname.startswith(name + ".")
                    for name in blocked
                ):
                    raise AssertionError("Retired import: " + fullname)

        sys.meta_path.insert(0, RetiredImportBlocker())
        for name in (
            "graphs.runner",
            "evals.llm.eval_graph",
            "scripts.run_graph",
        ):
            importlib.import_module(name)
        """
    )
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(project_root / "src"), str(project_root)]
        ),
        "AZURE_API_KEY": "test-key",
        "AZURE_API_BASE": "https://example.test",
        "AZURE_API_VERSION": "test-version",
    }

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_investigation_entry_points_import_without_mlflow_or_databricks():
    project_root = Path(__file__).resolve().parents[2]
    code = dedent(
        """
        import importlib
        import importlib.abc
        import sys

        blocked = ("mlflow", "databricks")

        class OptionalImportBlocker(importlib.abc.MetaPathFinder):
            def find_spec(self, fullname, path=None, target=None):
                if any(
                    fullname == name or fullname.startswith(name + ".")
                    for name in blocked
                ):
                    raise AssertionError("Optional import: " + fullname)

        sys.meta_path.insert(0, OptionalImportBlocker())
        for name in ("config", "graphs.runner", "scripts.run_graph"):
            importlib.import_module(name)

        import config

        assert config.configure_tracing_from_env() is False
        """
    )
    environment = {
        **os.environ,
        "PYTHONPATH": os.pathsep.join(
            [str(project_root / "src"), str(project_root)]
        ),
        "AZURE_API_KEY": "test-key",
        "AZURE_API_BASE": "https://example.test",
        "AZURE_API_VERSION": "test-version",
        "AI_RCA_ENABLE_TRACING": "false",
    }

    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=project_root,
        env=environment,
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
