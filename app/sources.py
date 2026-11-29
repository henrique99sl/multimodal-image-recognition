"""Image sources: public Hugging Face datasets, Google Drive and local folders.

No source requires storing the images. Each image is downloaded to a temporary
file, analyzed and deleted (unless KEEP_IMAGES=true). The database only keeps
the reference (source_id + link), such as the Drive ID.
"""
from __future__ import annotations

import logging
import mimetypes
import shutil
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Iterable, Iterator
from urllib.parse import unquote, urlparse

import httpx

from .config import settings

log = logging.getLogger(__name__)


@dataclass
class SourceImage:
    source: str                 # hf | drive | local | upload
    id: str                     # unique source_id
    name: str
    path: str
    mime_type: str | None = None
    checksum: str | None = None  # tells whether it changed (Drive)
    modified: str | None = None
    link: str | None = None
    metadata: dict = field(default_factory=dict)
    fetch: Callable[[Path], Path] | None = None


# ============================================================ Hugging Face

DATASETS_SERVER = "https://datasets-server.huggingface.co"

# Suggested public datasets, one per image type. Always check the license on the
# dataset page before redistributing images (see DATASETS.md).
PRESETS: dict[str, dict] = {
    "coco": {"dataset": "rafaelpadilla/coco2017", "split": "val", "kind": "object photos"},
    "cord": {"dataset": "naver-clova-ix/cord-v2", "split": "test", "kind": "documents (receipts)"},
    "ai2d": {"dataset": "lmms-lab-encoder/ai2d", "split": "test", "kind": "diagrams"},
    "websight": {"dataset": "HuggingFaceM4/WebSight", "split": "train", "kind": "web page screenshots"},
}


def _hf_client() -> httpx.Client:
    headers = {"Authorization": f"Bearer {settings.hf_token}"} if settings.hf_token else {}
    return httpx.Client(base_url=DATASETS_SERVER, headers=headers, timeout=60, follow_redirects=True)


HF_ATTEMPTS = 4
HF_RETRY_STATUS = {429, 500, 502, 503, 504}


def _retry(what: str, fn, attempts: int | None = None):
    """The dataset viewer often returns 503/429: retry before giving up."""
    attempts = attempts or HF_ATTEMPTS
    for attempt in range(attempts):
        try:
            return fn()
        except httpx.HTTPStatusError as e:
            if e.response.status_code not in HF_RETRY_STATUS or attempt == attempts - 1:
                raise
            err: Exception = e
            wait = e.response.headers.get("retry-after", "")
            delay = min(int(wait), 60) if wait.isdigit() else 2 ** (attempt + 1)
        except httpx.TransportError as e:
            if attempt == attempts - 1:
                raise
            err, delay = e, 2 ** (attempt + 1)
        log.warning("%s: %s; retrying in %ss", what, type(err).__name__, delay)
        time.sleep(delay)


def _hf_get(client: httpx.Client, path: str, params: dict, attempts: int | None = None) -> dict:
    def call():
        r = client.get(path, params=params)
        r.raise_for_status()
        return r.json()

    return _retry(f"Hugging Face {path}", call, attempts)


def hf_resolve(client: httpx.Client, dataset: str, config: str | None, split: str | None) -> tuple[str, str]:
    """Work out config/split when they are not given."""
    if config and split:
        return config, split
    splits = _hf_get(client, "/splits", {"dataset": dataset}).get("splits", [])
    if not splits:
        raise ValueError(f"Dataset {dataset} has no splits available in the dataset viewer")
    candidates = [s for s in splits if (not config or s["config"] == config)]
    for pref in ([split] if split else []) + ["validation", "val", "test", "train"]:
        for s in candidates:
            if s["split"] == pref:
                return s["config"], s["split"]
    s = (candidates or splits)[0]
    return s["config"], s["split"]


def _image_column(features: list[dict], wanted: str | None) -> str:
    if wanted:
        return wanted
    for f in features:
        if isinstance(f.get("type"), dict) and f["type"].get("_type") == "Image":
            return f["name"]
    raise ValueError("No image column found in this dataset (use --image-column)")


def _small_metadata(row: dict, image_col: str, max_chars: int = 2000) -> dict:
    """Keep the dataset labels (useful for evaluation), without huge fields."""
    import json

    out = {}
    for k, v in row.items():
        if k == image_col or (isinstance(v, dict) and "src" in v):
            continue
        s = json.dumps(v, ensure_ascii=False, default=str)
        out[k] = v if len(s) <= max_chars else f"<{len(s)} characters omitted>"
    return out


def _download_url(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)

    def call():
        with httpx.stream("GET", url, timeout=60, follow_redirects=True) as r:
            r.raise_for_status()
            with open(dest, "wb") as f:
                for chunk in r.iter_bytes():
                    f.write(chunk)
        return dest

    return _retry("Download", call)


def hf_source(
    dataset: str,
    config: str | None = None,
    split: str | None = None,
    limit: int = 50,
    offset: int = 0,
    image_column: str | None = None,
    attempts: int | None = None,
) -> Iterator[SourceImage]:
    """Read rows of a public dataset through the dataset viewer API (without downloading it)."""
    client = _hf_client()
    config, split = hf_resolve(client, dataset, config, split)
    log.info("Hugging Face: %s [%s/%s] starting at row %d", dataset, config, split, offset)
    got, page = 0, 100
    while got < limit:
        data = _hf_get(client, "/rows", {
            "dataset": dataset, "config": config, "split": split,
            "offset": offset + got, "length": min(page, limit - got),
        }, attempts)
        rows = data.get("rows", [])
        if not rows:
            break
        col = _image_column(data.get("features", []), image_column)
        for item in rows:
            idx, row = item["row_idx"], item["row"]
            cell = row.get(col)
            if not isinstance(cell, dict) or not cell.get("src"):
                continue
            src = cell["src"]
            ext = Path(urlparse(src).path).suffix or ".jpg"
            yield SourceImage(
                source="hf",
                id=f"hf:{dataset}/{config}/{split}/{idx}",
                name=f"{dataset.split('/')[-1]}_{split}_{idx}{ext}",
                path=f"{dataset}/{config}/{split}/{idx}",
                mime_type=mimetypes.guess_type(f"x{ext}")[0],
                link=f"https://huggingface.co/datasets/{dataset}/viewer/{config}/{split}?row={idx}",
                metadata={"dataset": dataset, "config": config, "split": split, "row_idx": idx,
                          "labels": _small_metadata(row, col), "src": src},
                fetch=lambda dest, u=src: _download_url(u, dest),
            )
        got += len(rows)
        if len(rows) < page and offset + got >= data.get("num_rows_total", 0):
            break


def hf_preset_mix(limit: int, offset: int = 0) -> Iterator[SourceImage]:
    """A balanced sample of all presets (e.g. 200 = 50 of each)."""
    per = max(1, limit // len(PRESETS))
    for name, p in PRESETS.items():
        try:
            yield from hf_source(p["dataset"], p.get("config"), p.get("split"), per, offset)
        except Exception as e:  # noqa: BLE001
            log.warning("Preset %s failed: %s", name, e)


def hf_check() -> list[dict]:
    """Check that the presets are reachable and show their image column."""
    client = _hf_client()
    out = []
    for name, p in PRESETS.items():
        try:
            config, split = hf_resolve(client, p["dataset"], p.get("config"), p.get("split"))
            data = _hf_get(client, "/rows", {"dataset": p["dataset"], "config": config, "split": split,
                                             "offset": 0, "length": 1})
            col = _image_column(data.get("features", []), None)
            out.append({"preset": name, "ok": True, "dataset": p["dataset"], "config": config, "split": split,
                        "image_column": col, "num_rows": data.get("num_rows_total")})
        except Exception as e:  # noqa: BLE001
            out.append({"preset": name, "ok": False, "dataset": p["dataset"], "error": str(e)})
    return out


def hf_single(source_id: str, attempts: int | None = None) -> SourceImage:
    """Rebuild an HF image from its source_id (for reprocessing)."""
    ref = source_id.removeprefix("hf:")
    parts = ref.split("/")
    dataset, config, split, idx = "/".join(parts[:-3]), parts[-3], parts[-2], int(parts[-1])
    img = next(hf_source(dataset, config, split, limit=1, offset=idx, attempts=attempts), None)
    if img is None:
        raise ValueError(f"Image {source_id} no longer exists in the dataset")
    return img


# ============================================================ Google Drive (optional)

def drive_source(folder_id: str | None = None, recursive: bool | None = None) -> Iterator[SourceImage]:
    from . import drive

    service = drive.get_service()
    folder = folder_id or settings.drive_folder_id
    if not folder:
        raise ValueError("Set DRIVE_FOLDER_ID in .env or use --folder")
    rec = settings.drive_recursive if recursive is None else recursive
    for f in drive.list_images(service, folder, rec):
        yield SourceImage(
            source="drive", id=f.id, name=f.name, path=f.path, mime_type=f.mime_type,
            checksum=f.md5, modified=f.modified, link=f.link,
            fetch=lambda dest, fid=f.id: drive.download(service, fid, dest),
        )


def drive_single(file_id: str) -> SourceImage:
    from . import drive

    service = drive.get_service()
    return SourceImage(source="drive", id=file_id, name=file_id, path=file_id,
                       fetch=lambda dest: drive.download(service, file_id, dest))


# ============================================================ Local folder

IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".heic", ".heif", ".bmp", ".tif", ".tiff", ".gif"}


def local_source(folder: Path) -> Iterable[SourceImage]:
    folder = folder.expanduser().resolve()
    for p in sorted(folder.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXT:
            rel = str(p.relative_to(folder))
            yield SourceImage(
                source="local", id=f"local:{rel}", name=p.name, path=rel,
                mime_type=mimetypes.guess_type(p.name)[0], link=p.as_uri(),
                fetch=lambda dest, src=p: Path(shutil.copy2(src, dest)),
            )


def refetchable(row: dict) -> SourceImage:
    """Fetch an already registered image again, to reprocess it."""
    src = row["source"]
    if src == "hf":
        return hf_single(row["source_id"])
    if src == "drive":
        img = drive_single(row["source_id"])
    elif src == "local" and row.get("link"):
        p = Path(unquote(urlparse(row["link"]).path))
        img = SourceImage(source="local", id=row["source_id"], name=row["name"], path=row["path"],
                          fetch=lambda dest: Path(shutil.copy2(p, dest)))
    else:
        raise ValueError(f"Images from source '{src}' cannot be fetched again")
    img.name, img.path, img.link = row["name"], row["path"], row["link"]
    img.checksum, img.mime_type = row["checksum"], row["mime_type"]
    return img
