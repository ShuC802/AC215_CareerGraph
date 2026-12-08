"""schemas/validate.py: the checker for the data contracts every service exchanges.

The example files must pass (they document the format), and a broken file must be refused,
so the checker is known to catch what it claims to catch.
"""

import json
import runpy
import shutil
import sys
from pathlib import Path

import pytest

SCHEMAS = Path(__file__).resolve().parents[2] / "schemas"


def validate(monkeypatch, folder: Path | None = None) -> None:
    monkeypatch.syspath_prepend(str(SCHEMAS))
    monkeypatch.setattr(sys, "argv", ["validate.py"] + ([str(folder)] if folder else []))
    runpy.run_path(str(SCHEMAS / "validate.py"), run_name="__main__")


@pytest.fixture
def examples(tmp_path):
    folder = tmp_path / "examples"
    shutil.copytree(SCHEMAS / "examples", folder)
    return folder


def edit(path: Path, change) -> None:
    data = json.loads(path.read_text(encoding="utf-8"))
    change(data)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_the_documented_examples_pass(monkeypatch, capsys):
    validate(monkeypatch)
    printed = capsys.readouterr().out
    assert "ok   cross-checks" in printed
    assert printed.count("ok   ") == 6       # five files + the cross-checks


def test_a_requirement_quote_that_is_not_in_the_posting_is_refused(monkeypatch, examples, capsys):
    edit(examples / "jd_requirements.json",
         lambda jd: jd["requirements"][0].update(source_quote="Ten years of experience with a tool that does not exist"))
    with pytest.raises(SystemExit) as stop:
        validate(monkeypatch, examples)
    assert stop.value.code == 1
    assert "quote not in JD" in capsys.readouterr().out


def test_files_about_different_jobs_are_refused(monkeypatch, examples, capsys):
    edit(examples / "match_result.json", lambda match: match.update(job_id="another-job"))
    with pytest.raises(SystemExit) as stop:
        validate(monkeypatch, examples)
    assert stop.value.code == 1
    assert "job_id differs" in capsys.readouterr().out


def test_a_file_that_breaks_the_contract_is_refused(monkeypatch, examples):
    from pydantic import ValidationError

    edit(examples / "preferences.json", lambda prefs: prefs.update(levels=["senior"]))
    with pytest.raises(ValidationError):
        validate(monkeypatch, examples)
