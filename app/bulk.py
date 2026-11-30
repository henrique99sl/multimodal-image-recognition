"""Bulk ingestion of the reference knowledge base (tens to hundreds of thousands of images).

No LLM here: each image gets a visual vector and the ground-truth labels of its dataset.
Images are read from the Parquet files of the dataset viewer, kept in memory only and never
written to disk.
The run is resumable (progress per dataset lives in PostgreSQL) and bounded by time and target.
"""
from __future__ import annotations

import hashlib
import io
import json
import logging
import time
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from math import gcd
from threading import Lock

import httpx
import numpy as np
from PIL import Image, ImageOps

from . import db, sources
from .catalog import BY_KEY, CATALOG, Source, labels_of
from .config import settings
from .embeddings import to_array
from .index import ImageIndex
from .sources import _hf_client, _hf_get, _image_column

log = logging.getLogger(__name__)
PAGE = 100


@dataclass
class BulkReport:
    added: int = 0
    duplicates: int = 0
    invalid: int = 0
    blocks: int = 0
    total: int = 0
    seconds: float = 0
    by_source: dict[str, int] = field(default_factory=dict)
    messages: list[str] = field(default_factory=list)


@dataclass
class Item:
    source_id: str
    link: str
    labels: list[str]
    sha256: str = ""
    array: np.ndarray | None = None
    error: str | None = None


def spread(done: int, n: int) -> int:
    """Visit the n blocks of a dataset in a scattered order: many datasets are sorted by class,
    and reading them in order would fill the index with a handful of classes."""
    if n <= 1:
        return 0
    step = max(1, int(n * 0.6180339887))
    while gcd(step, n) != 1:
        step += 1
    return (done * step) % n


def decode(data: bytes, item: Item) -> Item:
    if len(data) > settings.max_file_mb * 1024 * 1024:
        item.error = "too large"
        return item
    item.sha256 = hashlib.sha256(data).hexdigest()
    try:
        with Image.open(io.BytesIO(data)) as im:
            im = ImageOps.exif_transpose(im)
            if min(im.size) < settings.min_side_px:
                item.error = "too small"
            else:
                item.array = to_array(im)
    except Exception as e:  # noqa: BLE001
        item.error = f"invalid: {e}"
    return item


@dataclass(frozen=True)
class Block:
    """A row group of a Parquet file: the unit that is read with a single request."""
    path: str
    group: int
    first_row: int
    rows: int


class Reader:
    """Reads datasets through the Parquet files of the dataset viewer (its bulk interface).

    Only the requested row groups are transferred, straight to memory: datasets are never
    downloaded in full and nothing is written to disk.
    """

    def __init__(self, workers: int = 8) -> None:
        self.api = _hf_client()
        self.pool = ThreadPoolExecutor(workers)
        self._blocks: dict[tuple[str, str], tuple[list[Block], list[dict]]] = {}
        self._lock = Lock()

    def _open(self, path: str):
        import pyarrow.parquet as pq
        from huggingface_hub import HfFileSystem

        fs = HfFileSystem(token=settings.hf_token or None)
        return pq.ParquetFile(fs.open(path, "rb", block_size=1 << 20, cache_type="readahead"), pre_buffer=True)

    def blocks(self, s: Source, split: str | None = None) -> tuple[list[Block], list[dict]]:
        """Blocks and column features of a split (only the footers of the files are read)."""
        split = split or s.split
        with self._lock:
            if (s.key, split) in self._blocks:
                return self._blocks[s.key, split]
            files = [f for f in _hf_get(self.api, "/parquet", {"dataset": s.dataset})["parquet_files"]
                     if f["config"] == s.config and f["split"] == split][:s.max_files]
            if not files:
                raise ValueError(f"{s.dataset} has no Parquet files for {s.config}/{split}")
            paths = [_hub_path(f["url"]) for f in files]
            schema = self._open(paths[0]).schema_arrow
            info = json.loads((schema.metadata or {}).get(b"huggingface", b"{}"))
            features = [{"name": k, "type": v} for k, v in info.get("info", {}).get("features", {}).items()]
            if not features:  # no metadata: an image is a {bytes, path} struct
                features = [{"name": f.name, "type": {"_type": "Image" if "bytes" in str(f.type) else "Value"}}
                            for f in schema if not str(f.type) == "binary"]
            out, row = [], 0
            for path, meta in zip(paths, self.pool.map(lambda p: self._open(p).metadata, paths)):
                for g in range(meta.num_row_groups):
                    n = meta.row_group(g).num_rows
                    out.append(Block(path, g, row, n))
                    row += n
            self._blocks[s.key, split] = out, features
            return out, features

    def read(self, s: Source, block: Block, split: str | None = None, start: int = 0,
             length: int | None = None) -> list[Item]:
        split = split or s.split
        _, features = self.blocks(s, split)
        col = _image_column(features, None)
        columns = [col, *s.label_path[:1]]
        table = self._open(block.path).read_row_group(block.group, columns=columns)
        table = table.slice(start, length)
        jobs = []
        for i, row in enumerate(table.to_pylist()):
            idx = block.first_row + start + i
            data = (row.pop(col) or {}).get("bytes")
            if data:
                jobs.append((data, Item(
                    f"hf:{s.dataset}/{s.config}/{split}/{idx}",
                    f"https://huggingface.co/datasets/{s.dataset}/viewer/{s.config}/{split}?row={idx}",
                    labels_of(s, features, row))))
        return list(self.pool.map(lambda j: decode(*j), jobs))

    def at(self, s: Source, row: int, split: str, length: int) -> list[Item]:
        """A few consecutive rows starting at (about) `row`."""
        blocks, _ = self.blocks(s, split)
        block = next((b for b in blocks if b.first_row <= row < b.first_row + b.rows), blocks[-1])
        start = max(0, min(row - block.first_row, block.rows - length))
        return self.read(s, block, split, start, length)

    def rows(self, s: Source, split: str) -> int:
        blocks, _ = self.blocks(s, split)
        return blocks[-1].first_row + blocks[-1].rows


def _hub_path(url: str) -> str:
    repo, file = url.removeprefix("https://huggingface.co/").split("/resolve/refs%2Fconvert%2Fparquet/")
    return f"{repo}@refs%2Fconvert%2Fparquet/{file}"


def _store(index: ImageIndex, conn, s: Source, items: list[Item], report: BulkReport) -> int:
    ok, seen = [], set()
    for it in items:
        if it.array is None or not it.labels:
            report.invalid += 1
        elif it.sha256 in seen:
            report.duplicates += 1
        else:
            seen.add(it.sha256)
            ok.append(it)
    known = db.kb_known(conn, [i.sha256 for i in ok])
    conn.commit()  # do not hold a transaction open while embedding
    fresh = [i for i in ok if i.sha256 not in known]
    report.duplicates += len(ok) - len(fresh)
    if fresh:
        vectors = index.embedder.arrays(np.stack([i.array for i in fresh]))
        index.add_references([
            {"source_id": i.source_id, "link": i.link, "labels": i.labels, "sha256": i.sha256,
             "dataset": s.key, "category": s.category} for i in fresh], vectors)
        # Qdrant first: if this commit fails, the same page is simply upserted again
        db.kb_insert(conn, s.key, [(i.source_id, i.sha256) for i in fresh], index.embedder.key)
    return len(fresh)


def run(index: ImageIndex, target: int, minutes: float = 60, only: list[str] | None = None,
        reader: Reader | None = None, catalog: list[Source] | None = None, ahead: int = 3) -> BulkReport:
    """Add references until the knowledge base has `target` images or the time runs out."""
    report, t0 = BulkReport(), time.monotonic()
    reader = reader or Reader()
    chosen = [BY_KEY[k] for k in only] if only else list(catalog or CATALOG)
    active = [s for s in chosen for _ in range(s.weight)]
    queue: deque = deque()  # (source, block number, future), consumed in order

    def read(s: Source, n: int) -> list[Item] | None:
        blocks, _ = reader.blocks(s)
        if n >= len(blocks) or n * PAGE >= s.cap:
            return None  # dataset exhausted
        return reader.read(s, blocks[spread(n, len(blocks))])

    def drop(s: Source) -> None:
        active[:] = [x for x in active if x is not s]
        for q in [q for q in queue if q[0] is s]:
            q[2].cancel()
            queue.remove(q)

    with db.connect() as conn, ThreadPoolExecutor(ahead) as pool:
        index.ensure(conn)
        report.total = db.kb_count(conn)
        submitted = db.kb_progress(conn)
        conn.commit()
        turn = 0
        try:
            while report.total < target and time.monotonic() - t0 < minutes * 60:
                while active and len(queue) < ahead:
                    s = active[turn % len(active)]
                    turn += 1
                    n = submitted.get(s.key, 0)
                    submitted[s.key] = n + 1
                    queue.append((s, n, pool.submit(read, s, n)))
                if not queue:
                    break
                s, n, fut = queue.popleft()
                try:
                    items = fut.result()
                except Exception as e:  # noqa: BLE001
                    log.warning("%s skipped for this run: %s", s.key, e)
                    report.messages.append(f"{s.key}: {type(e).__name__}: {e}"[:300])
                    items = None
                if items is None:
                    drop(s)
                    continue
                added = sum(_store(index, conn, s, items[i:i + PAGE], report) for i in range(0, len(items), PAGE))
                db.kb_set_progress(conn, s.key, n + 1)
                conn.commit()
                report.added += added
                report.total += added
                report.blocks += 1
                report.by_source[s.key] = report.by_source.get(s.key, 0) + added
                if report.blocks % 10 == 0:
                    dt = time.monotonic() - t0
                    log.info("%d references (+%d, %.1f images/s)", report.total, report.added, report.added / dt)
        finally:
            for _, _, f in queue:
                f.cancel()
    report.seconds = round(time.monotonic() - t0, 1)
    return report


def plan(reader: Reader | None = None, catalog: list[Source] | None = None) -> dict:
    """What `run` would do next, without writing or embedding anything: it reads the next block of
    each dataset, decodes it, and checks how many of its images are new."""
    reader = reader or Reader()
    with db.connect() as conn:
        total, progress = db.kb_count(conn), db.kb_progress(conn)
    out: dict = {"total": total, "sources": {}}
    for s in catalog or CATALOG:
        n = progress.get(s.key, 0)
        try:
            blocks, _ = reader.blocks(s)
            limit = min(len(blocks), -(-s.cap // PAGE))
            info = {"blocks_done": n, "blocks": limit}
            if n < limit:
                items = reader.read(s, blocks[spread(n, len(blocks))], length=PAGE)
                ok = [i for i in items if i.array is not None and i.labels]
                with db.connect() as conn:  # not held open during the download
                    known = db.kb_known(conn, [i.sha256 for i in ok])
                info |= {"read": len(items), "valid": len(ok), "new": sum(i.sha256 not in known for i in ok)}
            out["sources"][s.key] = info
        except Exception as e:  # noqa: BLE001
            out["sources"][s.key] = {"error": f"{type(e).__name__}: {e}"[:200]}
    return out


def refetch(source_id: str) -> bytes:
    """Original bytes of one reference image. A single attempt: it runs while a user is waiting."""
    url = sources.hf_single(source_id, attempts=1).metadata["src"]
    r = httpx.get(url, timeout=15, follow_redirects=True)
    r.raise_for_status()
    return r.content
