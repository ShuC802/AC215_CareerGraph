"""The submission entrypoint must not serve an unprepared chunk index."""

import json
import os
import shutil
from pathlib import Path
import subprocess
import sys

import pytest


@pytest.mark.skipif(shutil.which("sh") is None, reason="needs a POSIX shell (runs in Linux CI)")
@pytest.mark.parametrize("prepare_status", [0, 23])
def test_ms2_startup_prepares_before_serving(tmp_path, prepare_status):
    repo = Path(__file__).resolve().parents[3]
    log = tmp_path / "calls.jsonl"
    docker = tmp_path / "docker"
    docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, sys\n"
        "with open(os.environ['MS2_CALL_LOG'], 'a') as stream:\n"
        "    stream.write(json.dumps([os.environ['COMPOSE_PROJECT_NAME'], sys.argv[1:]]) + '\\n')\n"
        "sys.exit(int(os.environ['MS2_PREPARE_STATUS']) if 'prepare-rag' in sys.argv else 0)\n"
    )
    docker.chmod(0o755)
    env = {**os.environ, "PATH": f"{tmp_path}{os.pathsep}{os.environ['PATH']}",
           "MS2_CALL_LOG": str(log), "MS2_PREPARE_STATUS": str(prepare_status)}
    env.pop("COMPOSE_PROJECT_NAME", None)
    if prepare_status:
        env["COMPOSE_PROJECT_NAME"] = "isolated-test"
    result = subprocess.run(["sh", "scripts/run_ms2.sh", "-f", "extra.yaml"],
                            cwd=repo, env=env, capture_output=True, text=True)
    calls = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    assert result.returncode == prepare_status
    assert len(calls) == (1 if prepare_status else 2)
    assert all(call[0] == ("isolated-test" if prepare_status else "careergraph-ms2") for call in calls)
    prefix = ["compose", "-f", "compose.yaml", "-f", "compose.local.yaml",
              "-f", "compose.rag.yaml", "-f", "extra.yaml"]
    assert calls[0][1] == prefix + ["run", "--build", "--rm", "api", "python",
                                  "src/retrieval/retrieve.py", "prepare-rag"]
    if not prepare_status:
        assert calls[1][1] == prefix + ["up", "-d", "--build", "--wait", "--wait-timeout", "120",
                                      "--force-recreate", "api", "frontend"]
