"""Send the secrets in .env to the cloud vaults, without ever printing them.

  python scripts/sync_secrets.py --dry-run   shows what would be sent (names only)
  python scripts/sync_secrets.py             sends them

Vaults (both free and encrypted, and values cannot be read back):
  GitHub Actions secrets    used by the workflows; needs the GitHub CLI (`gh auth login`)
  Hugging Face Space        used by the deployed app; only if HF_SPACE and HF_WRITE_TOKEN are in .env
Run it again after rotating a key.
"""
import argparse
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

ENV = Path(__file__).resolve().parent.parent / ".env"
GITHUB = ["DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "HF_TOKEN", "HF_WRITE_TOKEN"]
SPACE = ["DATABASE_URL", "QDRANT_URL", "QDRANT_API_KEY", "ADMIN_API_KEY"]
MIN_ADMIN_KEY = 24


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
    if env.get("HF_SPACE") and len(env.get("ADMIN_API_KEY", "")) < MIN_ADMIN_KEY:
        out.append(f"ADMIN_API_KEY needs at least {MIN_ADMIN_KEY} characters "
                   "(python -c 'import secrets; print(secrets.token_urlsafe(32))')")
    return out


def to_github(env: dict[str, str]) -> None:
    for name in GITHUB:
        if env.get(name):  # through stdin: arguments are visible to every process
            subprocess.run(["gh", "secret", "set", name], input=env[name], text=True, check=True, capture_output=True)
            print("GitHub secret:", name)
    if env.get("HF_SPACE"):
        subprocess.run(["gh", "variable", "set", "HF_SPACE", "--body", env["HF_SPACE"]], check=True, capture_output=True)
        print("GitHub variable: HF_SPACE")


def to_space(env: dict[str, str]) -> None:
    from huggingface_hub import HfApi

    api = HfApi(token=env["HF_WRITE_TOKEN"])
    for name in SPACE:
        if env.get(name):
            api.add_space_secret(env["HF_SPACE"], name, env[name])
            print("Space secret:", name)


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
    space = bool(env.get("HF_SPACE") and env.get("HF_WRITE_TOKEN"))
    if a.dry_run:
        print("GitHub:", ", ".join(k for k in GITHUB if env.get(k)))
        print("Space:", ", ".join(k for k in SPACE if env.get(k)) if space else "skipped (no HF_SPACE / HF_WRITE_TOKEN)")
        return 0
    try:
        to_github(env)
        if space:
            to_space(env)
    except FileNotFoundError:
        print("The GitHub CLI (gh) is not installed", file=sys.stderr)
        return 1
    except subprocess.CalledProcessError as e:  # its message has the command, never the value
        print("GitHub refused:", e.stderr.strip()[:300], file=sys.stderr)
        return 1
    except Exception as e:  # noqa: BLE001 - the text could include a value
        print("The Space refused:", type(e).__name__, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
