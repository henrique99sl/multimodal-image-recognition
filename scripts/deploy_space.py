"""Publish the app to a Hugging Face Space (Docker SDK) and wait until it is healthy.

Needs HF_WRITE_TOKEN and HF_SPACE (user/name). The Space must already exist: creating one is a
decision for its owner (name, visibility). Secrets of the app are set in the Space settings.
"""
import io
import os
import sys
import time
from pathlib import Path

import httpx
from huggingface_hub import CommitOperationAdd, HfApi

ROOT = Path(__file__).resolve().parent.parent
FILES = ["Dockerfile", "requirements.txt", "LICENSE", ".dockerignore"]
FOLDERS = ["app", "sql"]   # an allowlist: nothing else can be published by accident
HEADER = "---\ntitle: Multimodal Image Recognition\nsdk: docker\napp_port: 7860\n---\n\n"
WAIT_SECONDS = 1800


def operations() -> list[CommitOperationAdd]:
    paths = [ROOT / f for f in FILES]
    for folder in FOLDERS:
        paths += [p for p in sorted((ROOT / folder).rglob("*"))
                  if p.is_file() and "__pycache__" not in p.parts and not p.name.startswith(".")]
    ops = [CommitOperationAdd(str(p.relative_to(ROOT)), str(p)) for p in paths]
    readme = (HEADER + (ROOT / "README.md").read_text()).encode()
    return [*ops, CommitOperationAdd("README.md", io.BytesIO(readme))]


def main() -> int:
    space, sha = os.environ["HF_SPACE"], os.environ.get("GITHUB_SHA", "manual")[:12]
    api = HfApi(token=os.environ["HF_WRITE_TOKEN"])
    api.create_commit(space, operations(), commit_message=f"Deploy {sha}", repo_type="space")
    deployed = api.space_info(space).sha
    deadline = time.monotonic() + WAIT_SECONDS
    while time.monotonic() < deadline:
        runtime = api.get_space_runtime(space)
        if runtime.stage in ("BUILD_ERROR", "RUNTIME_ERROR", "CONFIG_ERROR", "NO_APP_FILE"):
            print(f"::error::The Space is in {runtime.stage}")
            return 1
        # The previous version keeps answering during the build: wait for this commit
        if runtime.stage == "RUNNING" and runtime.raw.get("sha", deployed) == deployed:
            url = f"https://{space.replace('/', '-').replace('_', '-').replace('.', '-').lower()}.hf.space/health"
            try:
                r = httpx.get(url, timeout=30, headers={"Authorization": f"Bearer {os.environ['HF_WRITE_TOKEN']}"})
                if r.status_code == 200:
                    print("Deployed and healthy")
                    return 0
            except httpx.HTTPError as e:
                print("Waiting:", type(e).__name__)
        time.sleep(15)
    print("::error::The Space did not become healthy in time")
    return 1


if __name__ == "__main__":
    sys.exit(main())
