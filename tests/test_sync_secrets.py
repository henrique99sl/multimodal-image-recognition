"""Secrets sync with a fake GitHub CLI: nothing is printed, nothing goes in the arguments."""
import importlib.util
import subprocess
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location("sync", Path(__file__).parent.parent / "scripts/sync_secrets.py")
sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sync)

GOOD = "# C=1\nDATABASE_URL=postgresql://u:pa=ss@db.example/x?sslmode=require\nQDRANT_URL=https://q.example:6333\n" \
       "QDRANT_API_KEY='qkey-value'\nHF_TOKEN=token-value\n"


@pytest.fixture
def run(monkeypatch, tmp_path):
    calls = []
    monkeypatch.setattr(sync, "ENV", tmp_path / ".env")
    monkeypatch.setattr(subprocess, "run", lambda cmd, **k: calls.append((cmd, k.get("input"))))

    def go(text, *args):
        (tmp_path / ".env").write_text(text)
        monkeypatch.setattr("sys.argv", ["sync", *args])
        return sync.main(), calls
    return go


def test_sends_through_stdin_and_prints_only_names(run, capsys):
    code, calls = run(GOOD)
    assert code == 0 and [c[0][3] for c in calls] == ["DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "HF_TOKEN"]
    assert dict((c[0][3], c[1]) for c in calls)["DATABASE_URL"].endswith("pa=ss@db.example/x?sslmode=require")
    shown = capsys.readouterr()
    everything = shown.out + shown.err + str([c[0] for c in calls])
    assert not any(v in everything for v in ("pa=ss", "qkey-value", "token-value"))


def test_dry_run_sends_nothing(run):
    assert run(GOOD, "--dry-run") == (0, [])


@pytest.mark.parametrize("text", [
    GOOD.replace("db.example", "localhost"), GOOD.replace("HF_TOKEN=token-value", "HF_TOKEN="),
    GOOD + "HF_SPACE=me/app\n", GOOD + "HF_EXPLAIN_SPACE=me/explain\n"])
def test_refuses_incomplete_or_local_configuration(run, text):
    assert run(text) == (1, [])
