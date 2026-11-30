"""Publishing the site: only the assembled files, no secrets, only to the right kind of Space."""
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.web import space_url

spec = importlib.util.spec_from_file_location("publish", Path(__file__).parent.parent / "scripts/publish_site.py")
publish = importlib.util.module_from_spec(spec)
spec.loader.exec_module(publish)


class Api:
    def __init__(self, sdk="static"):
        self.sdk, self.commits = sdk, []

    def space_info(self, space):
        return SimpleNamespace(sdk=self.sdk, sha="abc")

    def list_repo_files(self, space, repo_type):
        return [".gitattributes", "README.md", "index.html", "style.css", "data/index-old.bin"]

    def create_commit(self, space, ops, **kw):
        self.commits.append((space, ops))


@pytest.fixture
def run(monkeypatch, tmp_path):
    (tmp_path / "site/data").mkdir(parents=True)
    (tmp_path / "site/index.html").write_text("<p>hi")
    (tmp_path / "site/data/index-new.bin").write_bytes(b"\0\1")
    (tmp_path / "site/data/manifest.json").write_text(json.dumps({"built": "now"}))
    (tmp_path / "site/.env").write_text("X=1")
    (tmp_path / "checks.json").write_text("[]")
    monkeypatch.setattr(publish, "ROOT", tmp_path)
    monkeypatch.setattr(publish, "wait_site", lambda space, built: built == "now")
    monkeypatch.setenv("HF_SPACE", "me/My_Site")
    monkeypatch.setenv("HF_WRITE_TOKEN", "token-value")

    def go(*args, api=None):
        api = api or Api()
        monkeypatch.setattr(publish, "HfApi", lambda token: api)
        monkeypatch.setattr("sys.argv", ["publish", str(tmp_path), *args])
        return publish.main(), api.commits, tmp_path
    return go


def test_publishes_only_the_site_and_removes_what_is_old(run, capsys):
    code, [(space, ops)], _ = run()
    paths = {op.path_in_repo: type(op).__name__ for op in ops}
    assert code == 0 and space == "me/My_Site"
    assert paths == {"index.html": "CommitOperationAdd", "README.md": "CommitOperationAdd",
                     "data/index-new.bin": "CommitOperationAdd", "data/manifest.json": "CommitOperationAdd",
                     "style.css": "CommitOperationDelete", "data/index-old.bin": "CommitOperationDelete"}
    out = capsys.readouterr()
    assert "token-value" not in out.out + out.err


def test_dry_run_writes_nothing(run):
    assert run("--dry-run")[:2] == (0, [])


def test_refuses_another_kind_of_space(run):
    assert run(api=Api("gradio"))[:2] == (1, [])


@pytest.mark.parametrize("secret", ["hf_" + "a" * 34, "postgresql://u:p4ss@host/db", "npg_" + "x" * 12])
def test_refuses_to_publish_a_secret(run, secret):
    run("--dry-run")
    folder = Path(publish.ROOT) / "site"
    (folder / "app.js").write_text(f"const x = '{secret}'")
    with pytest.raises(SystemExit, match="secret"):
        run()


def test_the_public_example_file_is_never_a_source_of_settings(run, monkeypatch):
    monkeypatch.delenv("HF_WRITE_TOKEN")
    (Path(publish.ROOT) / ".env.example").write_text("HF_WRITE_TOKEN=leaked\n")
    assert run()[:2] == (1, [])


def test_addresses():
    assert publish.host("Me/My_Site.x", True) == "https://me-my-site-x.static.hf.space"
    assert space_url("Me/My_Site") == publish.host("Me/My_Site", False) == "https://me-my-site.hf.space"
    assert space_url("") == ""
