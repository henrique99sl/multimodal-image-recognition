"""Publish what `python -m app.web build` assembled to Hugging Face Spaces, and check that it is online.

  python scripts/publish_site.py dist             the site (static Space, free, no server)
  python scripts/publish_site.py dist --explain   the Explain Space (Gradio on ZeroGPU, free)
  --dry-run                                       lists what would change and writes nothing

Needs HF_SPACE (or HF_EXPLAIN_SPACE) and HF_WRITE_TOKEN in the environment or in .env. The Space must
already exist: creating one is a decision for its owner. No secret is ever sent to a Space.
"""
import argparse
import io
import json
import os
import re
import sys
import time
from pathlib import Path

import httpx
from huggingface_hub import CommitOperationAdd, CommitOperationDelete, HfApi

ROOT = Path(__file__).resolve().parent.parent
KEEP = {".gitattributes"}
SECRET = re.compile(rb"hf_[A-Za-z0-9]{30,}|npg_[A-Za-z0-9]{10,}|AIza[A-Za-z0-9_-]{30,}|postgres(?:ql)?://[^\s:@\"']+:[^\s@\"']+@|"
                    rb"eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.")
# The documented example of the local container is not a secret
EXAMPLES = (b"postgresql://pipeline:pipeline@", b"postgresql://user:pass@")
HEADER = """---
title: Image Recognition
emoji: 🔎
colorFrom: green
colorTo: gray
sdk: static
app_file: index.html
pinned: false
license: mit
short_description: Identifies images in your browser, with evidence
custom_headers:
  cross-origin-embedder-policy: credentialless
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
---

Generated from the main repository: do not edit the files here. Nothing runs on a server: the model and the
index of references run in the browser of the visitor, and the photo never leaves the device.

Non-commercial demonstration. It does not redistribute any image, only numeric descriptors, labels and links
to public datasets, which belong to their authors and keep their own licenses.

Model: [SigLIP2](https://huggingface.co/google/siglip2-base-patch16-224) (Apache 2.0), in the
[ONNX version](https://huggingface.co/onnx-community/siglip2-base-patch16-224-ONNX) of onnx-community.
"""


def setting(name: str) -> str:
    """The environment first, then .env (never .env.example: that file is public)."""
    env = ROOT / ".env"
    lines = env.read_text().splitlines() if env.exists() else []
    stored = dict(x.split("=", 1) for x in lines if "=" in x and not x.lstrip().startswith("#"))
    return (os.environ.get(name) or stored.get(name, "")).strip().strip("\"'")


def collect(folder: Path, readme: str | None) -> dict[str, bytes]:
    files = {str(p.relative_to(folder)): p.read_bytes() for p in sorted(folder.rglob("*"))
             if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")}
    if readme is not None:
        files["README.md"] = readme.encode()
    for name, data in files.items():
        for m in SECRET.finditer(data):
            if not m.group().startswith(EXAMPLES):
                raise SystemExit(f"{name} seems to contain a secret: nothing was published")
    return files


def plan(files: dict[str, bytes], remote: list[str]) -> list:
    return [*(CommitOperationAdd(k, io.BytesIO(v)) for k, v in files.items()),
            *(CommitOperationDelete(x) for x in remote if x not in files and x not in KEEP)]


def host(space: str, static: bool) -> str:
    name = re.sub(r"[^a-z0-9]+", "-", space.lower()).strip("-")
    return f"https://{name}.static.hf.space" if static else f"https://{name}.hf.space"


def wait_site(space: str, built: str, seconds: int = 300) -> bool:
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        try:
            r = httpx.get(f"{host(space, True)}/data/manifest.json", timeout=30, follow_redirects=True)
            if r.status_code == 200 and r.json().get("built") == built:
                return True
            print("Waiting: HTTP", r.status_code)
        except (httpx.HTTPError, ValueError) as e:
            print("Waiting:", type(e).__name__)
        time.sleep(10)
    return False


def wait_explain(api: HfApi, space: str, seconds: int = 1800) -> bool:
    sha, deadline = api.space_info(space).sha, time.monotonic() + seconds
    while time.monotonic() < deadline:
        runtime = api.get_space_runtime(space)
        if runtime.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
            print(f"::error::The Space is in {runtime.stage}")
            return False
        if runtime.stage == "RUNNING" and runtime.raw.get("sha", sha) == sha:
            return True
        time.sleep(15)
    return False


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("dist", type=Path)
    p.add_argument("--explain", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    space, token = setting("HF_EXPLAIN_SPACE" if a.explain else "HF_SPACE"), setting("HF_WRITE_TOKEN")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", space) or not token:
        print("HF_WRITE_TOKEN and the name of the Space (user/name) must be set", file=sys.stderr)
        return 1
    folder = a.dist / ("explain" if a.explain else "site")
    if not (folder / ("explain.py" if a.explain else "index.html")).is_file():
        print(f"{folder} is not a complete build", file=sys.stderr)
        return 1
    files = collect(folder, None if a.explain else HEADER)
    api = HfApi(token=token)
    info = api.space_info(space)
    if info.sdk != ("gradio" if a.explain else "static"):
        print(f"{space} is a {info.sdk} Space: nothing was published", file=sys.stderr)
        return 1
    ops = plan(files, api.list_repo_files(space, repo_type="space"))
    for op in ops:
        print("delete" if isinstance(op, CommitOperationDelete) else f"write {len(files[op.path_in_repo]):>10,} B", op.path_in_repo)
    if a.dry_run:
        return 0
    api.create_commit(space, ops, commit_message=f"Deploy {os.environ.get('GITHUB_SHA', 'manual')[:12]}", repo_type="space")
    built = json.loads((a.dist / "site/data/manifest.json").read_text())["built"]
    if not (wait_explain(api, space) if a.explain else wait_site(space, built)):
        print("::error::It was published but did not answer in time", file=sys.stderr)
        return 1
    print("Online:", host(space, not a.explain))
    return 0


if __name__ == "__main__":
    sys.exit(main())
