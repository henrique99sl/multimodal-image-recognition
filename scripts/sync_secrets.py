"""Send the secrets in .env to GitHub Actions, without ever printing them.

  python scripts/sync_secrets.py --dry-run   shows what would be sent (names only)
  python scripts/sync_secrets.py             sends them

They are encrypted there and cannot be read back. Needs the GitHub CLI (`gh auth login`). The public
Spaces receive no secret at all: the site has no server, and the Explain Space does not need any.
Run it again after rotating a key.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

ENV = Path(__file__).resolve().parent.parent / ".env"
GITHUB = ["DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "HF_TOKEN", "HF_WRITE_TOKEN"]
VARIABLES = ["HF_SPACE", "HF_EXPLAIN_SPACE"]


def read_env(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            out[key.strip()] = value.strip().strip("\"'")
    return out


def problems(env: dict[str, str]) -> list[str]:
    out = [f"{k} is empty" for k in ("DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "HF_TOKEN") if not env.get(k)]
    for k in ("DATABASE_URL", "QDRANT_URL"):
        if env.get(k) and urlparse(env[k]).hostname in ("localhost", "127.0.0.1", "::1", None):
            out.append(f"{k} points to this computer: the cloud cannot reach it")
    for k in VARIABLES:
        if env.get(k) and not env.get("HF_WRITE_TOKEN"):
            out.append(f"{k} needs HF_WRITE_TOKEN to publish to it")
    return out


def to_github(env: dict[str, str]) -> None:
    for name in GITHUB:
        if env.get(name):  # through stdin: arguments are visible to every process
            subprocess.run(["gh", "secret", "set", name], input=env[name], text=True, check=True, capture_output=True)
            print("GitHub secret:", name)
    for name in VARIABLES:
        if env.get(name):
            subprocess.run(["gh", "variable", "set", name, "--body", env[name]], check=True, capture_output=True)
            print("GitHub variable:", name)


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if not ENV.exists():
        print("There is no .env file", file=sys.stderr)
        return 1
    env = read_env(ENV.read_text())
    if found := problems(env):
        print("Nothing was sent:", *found, sep="\n- ", file=sys.stderr)
        return 1
    if a.dry_run:
        print("Secrets:", ", ".join(k for k in GITHUB if env.get(k)))
        print("Variables:", ", ".join(k for k in VARIABLES if env.get(k)) or "none")
        return 0
    try:
        to_github(env)
    except FileNotFoundError:
        print("The GitHub CLI (gh) is not installed", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:  # its message has the command, never the value
        print("GitHub refused:", e.stderr.strip()[:300], file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
