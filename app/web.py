"""Public site without a server: the visitor's browser identifies the image.

  python -m app.web build --out dist --gates eval/gates.json   exports, evaluates and assembles the site

The references are compressed (PCA + int8) into one file that the browser downloads next to a 4-bit
SigLIP2. `WebIndex` reads the same files, so the evaluation and the optional "Explain" Space measure
and use exactly what is published. Nothing is assembled if a quality gate fails.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import re
import shutil
import sys
import tarfile
from base64 import b64encode
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import numpy as np

from .catalog import CATALOG
from .embeddings import VISUAL_DIM, VISUAL_REPO, VISUAL_REV, Embedder
from .evidence import DATA, Vocabulary, load_calibration, prompt_for

log = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parent.parent
FORMAT = 1
DIM = 256
VISION_FILE = "onnx/vision_model_q4f16.onnx"
ORT_VERSION = "1.31.1"
ORT_FILES = ("ort.wasm.min.mjs", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm")
ORT_LOCK = DATA / "onnxruntime-web.json"
PAGE_FILES = ("index.html", "style.css", "app.js", "worker.js", "core.js", "canvas.js", "qwen.js")
# Allowlist of what the Explain Space needs: nothing else can be published by accident
EXPLAIN_FILES = ("README.md", "explain.py", "requirements.txt", "packages.txt")
EXPLAIN_APP = ("__init__", "bulk", "catalog", "config", "db", "embeddings", "evidence", "imaging", "index", "lexical",
               "ocr", "pipeline", "prompts", "rag", "schemas", "sources", "vision", "web")
CHECKS = 12   # held-out images that the JavaScript must answer exactly like Python


class WebEmbedder(Embedder):
    """Same model and vector space as the index, with the 4-bit weights that the browser downloads."""
    vision_file = VISION_FILE

    @lru_cache(maxsize=4096)  # noqa: B019 - one instance per process
    def text_for_image(self, text: str) -> list[float]:
        return super().text_for_image(text)


# ---------------------------------------------------------------- Compression

def compress(vectors: np.ndarray, dim: int = DIM) -> dict[str, np.ndarray]:
    """score(q) = codes @ (scale * basis.T @ (q - mean)) + bias + (q - mean) @ mean"""
    v = vectors.astype(np.float32)
    v /= np.linalg.norm(v, axis=1, keepdims=True)
    dim = min(dim, v.shape[1])
    mean = v.mean(axis=0)
    _, u = np.linalg.eigh(np.cov((v - mean).T))
    basis = u[:, ::-1][:, :dim].astype(np.float32)
    z = (v - mean) @ basis
    scale = np.maximum(np.abs(z).max(axis=0), 1e-9) / 127
    return {"codes": np.round(z / scale).astype(np.int8), "scale": scale.astype(np.float32), "mean": mean,
            "basis": basis, "bias": (v @ mean).astype(np.float32)}


def _ordered(references: list[dict]) -> list[dict]:
    return sorted(references, key=lambda r: r["source_id"])


def save(out: Path, references: list[dict], vocabulary: Vocabulary, embedder: Embedder, calibration: dict,
         dim: int = DIM) -> dict:
    """Write index-<hash>.bin and manifest.json. `references`: payload + `vector`."""
    refs = _ordered(references)
    if not refs:
        raise ValueError("There are no references to export")
    packed = compress(np.stack([r["vector"] for r in refs]), dim)
    # Labels that the evidence treats as free text still need their text vector in the browser
    extra = sorted({x for r in refs for x in r["labels"]} - set(vocabulary.labels))
    labels = [*vocabulary.labels, *extra]
    text = np.concatenate([vocabulary.vectors.astype(np.float32),
                           np.array([embedder.text_for_image(prompt_for(x)) for x in extra],
                                    dtype=np.float32).reshape(len(extra), vocabulary.vectors.shape[1])])
    position = {x: i for i, x in enumerate(labels)}
    sets: dict[tuple, int] = {}
    sources: dict[tuple, int] = {}
    set_ids, source_ids, rows = [], [], []
    for r in refs:
        prefix, row = r["source_id"].rsplit("/", 1)
        set_ids.append(sets.setdefault(tuple(position[x] for x in r["labels"]), len(sets)))
        source_ids.append(sources.setdefault((prefix, r["dataset"], r["category"]), len(sources)))
        rows.append(int(row))
    arrays = {**packed, "text": text.astype(np.float16), "set": np.array(set_ids, dtype=np.uint32),
              "source": np.array(source_ids, dtype=np.uint32), "row": np.array(rows, dtype=np.uint32)}
    blob, sections = io.BytesIO(), {}
    for name, a in arrays.items():
        blob.write(b"\0" * (-blob.tell() % 8))  # typed arrays need aligned offsets
        sections[name] = {"offset": blob.tell(), "type": a.dtype.name, "shape": list(a.shape)}
        blob.write(a.tobytes())
    data = blob.getvalue()
    out.mkdir(parents=True, exist_ok=True)
    file = f"index-{hashlib.sha256(data).hexdigest()[:12]}.bin"
    (out / file).write_bytes(data)
    manifest = {
        "format": FORMAT, "model_key": embedder.key, "index": {"file": file, "bytes": len(data)},
        "count": len(refs), "sections": sections, "vocabulary": len(vocabulary.labels), "labels": labels,
        "parents": {k: sorted(v) for k, v in sorted(vocabulary.parents.items())},
        "sets": [list(s) for s in sets],
        "sources": [{"prefix": p, "dataset": d, "category": c} for p, d, c in sources],
        "calibration": {k: v for k, v in calibration.items() if k != "info"},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    return manifest


def link_of(prefix: str, row: int) -> str:
    """hf:<owner>/<dataset>/<config>/<split> -> page of the dataset viewer"""
    dataset, config, split = prefix.removeprefix("hf:").rsplit("/", 2)
    return f"https://huggingface.co/datasets/{dataset}/viewer/{config}/{split}?row={row}"


class WebIndex:
    """The exported files, with the part of `ImageIndex` that identification and evaluation need."""

    def __init__(self, folder: Path, embedder: Embedder | None = None) -> None:
        m = json.loads((folder / "manifest.json").read_text())
        if m["format"] != FORMAT:
            raise RuntimeError(f"Unknown index format {m['format']}")
        self.embedder, self.manifest = embedder or WebEmbedder(), m
        if m["model_key"] != self.embedder.key:
            raise RuntimeError("The exported index belongs to other models: build it again")
        raw = (folder / m["index"]["file"]).read_bytes()
        s = {k: np.frombuffer(raw, dtype=v["type"], count=int(np.prod(v["shape"])), offset=v["offset"])
             .reshape(v["shape"]) for k, v in m["sections"].items()}
        self._s, self._codes = s, s["codes"].astype(np.float32)
        n = m["vocabulary"]
        self._vocabulary = Vocabulary(m["labels"][:n], s["text"][:n], {k: set(v) for k, v in m["parents"].items()})
        self._position: dict[str, int] | None = None

    def count(self) -> int:
        return self.manifest["count"]

    def _scores(self, visual) -> np.ndarray:
        q, s = np.asarray(visual, dtype=np.float32), self._s
        c = q - s["mean"]
        return self._codes @ (s["scale"] * (s["basis"].T @ c)) + s["bias"] + float(c @ s["mean"])

    def _payload(self, i: int, score: float) -> dict:
        m, src = self.manifest, self.manifest["sources"][self._s["source"][i]]
        row = int(self._s["row"][i])
        return {"source_id": f"{src['prefix']}/{row}", "link": link_of(src["prefix"], row),
                "labels": [m["labels"][x] for x in m["sets"][self._s["set"][i]]], "dataset": src["dataset"],
                "category": src["category"], "kind": "reference", "similarity": score}

    def neighbors(self, visual, limit: int = 50, kind: str | None = "reference") -> list[dict]:
        scores = self._scores(visual)
        limit = min(limit, len(scores))
        top = np.argpartition(-scores, limit - 1)[:limit]
        return [self._payload(int(i), float(scores[i])) for i in top[np.argsort(-scores[top], kind="stable")]]

    def search_text(self, *_, **__) -> list[dict]:
        return []  # the exported file has no full-text index

    def similarity(self, source_id: str, visual) -> float:
        if self._position is None:
            self._position = {f"{self.manifest['sources'][s]['prefix']}/{r}": i
                              for i, (s, r) in enumerate(zip(self._s["source"], self._s["row"]))}
        i = self._position.get(source_id)
        return float(self._scores(visual)[i]) if i is not None else 0.0


# ---------------------------------------------------------------- Build

def space_url(space: str) -> str:
    """user/Name -> https://user-name.hf.space"""
    return f"https://{re.sub(r'[^a-z0-9]+', '-', space.lower()).strip('-')}.hf.space" if space else ""


def read_references(index, page: int = 1000) -> list[dict]:
    """Every reference of the search index, with its visual vector (reads only)."""
    from qdrant_client import models as qm

    flt = qm.Filter(must=[qm.FieldCondition(key="kind", match=qm.MatchValue(value="reference"))])
    out, offset = [], None
    while True:
        points, offset = index.client.scroll(
            index.collection, scroll_filter=flt, limit=page, offset=offset, with_vectors=["visual"],
            with_payload=["labels", "source_id", "dataset", "category"], timeout=60)
        out += [{**p.payload, "vector": np.asarray(p.vector["visual"], dtype=np.float16)} for p in points]
        if offset is None:
            return out
        if len(out) % 10_000 < page:
            log.info("%d references read", len(out))


def fetch_runtime(out: Path) -> None:
    """onnxruntime-web from npm. The lock file pins the package and each file that is used."""
    import httpx

    lock = json.loads(ORT_LOCK.read_text())
    r = httpx.get(f"https://registry.npmjs.org/onnxruntime-web/-/onnxruntime-web-{ORT_VERSION}.tgz",
                  timeout=300, follow_redirects=True)
    r.raise_for_status()
    digest = "sha512-" + b64encode(hashlib.sha512(r.content).digest()).decode()
    if lock["version"] != ORT_VERSION or digest != lock["integrity"]:
        raise RuntimeError("onnxruntime-web does not match its lock file")
    out.mkdir(parents=True, exist_ok=True)
    with tarfile.open(fileobj=io.BytesIO(r.content)) as tar:
        for name in ORT_FILES:
            (out / name).write_bytes(tar.extractfile(f"package/dist/{name}").read())


def write_checks(out: Path, index: WebIndex, data: list) -> None:
    """Answers that the JavaScript must reproduce. Not published: the images are public dataset images,
    reduced to 224x224, and only exist during the build."""
    from . import rag
    from .evidence import Evidence

    picked = data[::max(1, len(data) // CHECKS)][:CHECKS]
    cal, checks = load_calibration(index.embedder.key), []
    for sm in picked:
        ev = Evidence(sm.visual, index.neighbors(sm.visual), index._vocabulary, cal, index.embedder)
        pixels = np.round((sm.array.transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8)
        checks.append({"pixels": b64encode(pixels.tobytes()).decode(), "vector": [float(x) for x in sm.visual],
                       "result": rag.evidence_result(ev, ev.rerank(ev.neighbors))})
    out.write_text(json.dumps(checks))


def build(out: Path, gates: Path, per_source: int, dump: Path | None, explain: str) -> int:
    from . import evaluate as ev
    from .bulk import Reader
    from .index import get_index

    if out.exists():
        if not (out / "site").is_dir() and any(out.iterdir()):
            raise RuntimeError(f"{out} is not a previous build: choose another folder")
        shutil.rmtree(out)
    site, embedder = out / "site", WebEmbedder()
    data = site / "data"
    vocabulary = Vocabulary.load(embedder.key)
    calibration = json.loads((DATA / "calibration.json").read_text())
    if vocabulary is None or calibration["model_key"] != embedder.key:
        raise RuntimeError("The calibration belongs to other models")
    references = _from_dump(dump) if dump else read_references(get_index())
    manifest = save(data, references, vocabulary, embedder, calibration)
    log.info("%d references exported", manifest["count"])

    index, reader = WebIndex(data, embedder), Reader()
    held_out = ev.samples(index, reader, per_source, "evaluate")
    metrics = ev.evaluate(index, reader, per_source, held_out)
    failed = ev.check_gates(metrics, json.loads(gates.read_text()))
    (out / "evaluation.json").write_text(json.dumps({**metrics, "failed_gates": failed}, indent=2) + "\n")
    print(json.dumps(metrics, indent=2))
    if failed:
        print("\n".join(["Quality gates failed, nothing was assembled:", *failed]), file=sys.stderr)
        shutil.rmtree(site)
        return 1
    write_checks(out / "checks.json", index, held_out)

    from huggingface_hub import hf_hub_download

    model = Path(hf_hub_download(VISUAL_REPO, VISION_FILE, revision=VISUAL_REV)).read_bytes()
    file = f"siglip2-{hashlib.sha256(model).hexdigest()[:12]}.onnx"
    (data / file).write_bytes(model)
    fetch_runtime(site / "ort")
    for name in PAGE_FILES:
        shutil.copy(ROOT / "web" / name, site / name)
    datasets = {s.key: s.dataset for s in CATALOG}
    manifest |= {
        "model": {"file": file, "bytes": len(model)}, "explain": space_url(explain), "explain_space": explain,
        "built": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "metrics": {k: v for k, v in metrics.items() if not isinstance(v, dict)},
        "datasets": {k: {"dataset": datasets.get(k, k), "images": n} for k, n in _counts(index).items()},
    }
    (data / "manifest.json").write_text(json.dumps(manifest, separators=(",", ":")) + "\n")
    assemble_explain(out / "explain", data, manifest)
    total = sum(p.stat().st_size for p in site.rglob("*") if p.is_file())
    print(f"Site ready in {site} ({total / 1e6:.0f} MB)")
    return 0


def assemble_explain(out: Path, data: Path, manifest: dict) -> None:
    """The code of the app, the index and the Gradio page. The same files as the site, so both agree."""
    for folder in (out / "app" / "model_data", out / "data"):
        folder.mkdir(parents=True)
    for name in EXPLAIN_FILES:
        shutil.copy(ROOT / "explain" / name, out / name)
    for name in EXPLAIN_APP:
        shutil.copy(ROOT / "app" / f"{name}.py", out / "app" / f"{name}.py")
    shutil.copy(DATA / "calibration.json", out / "app" / "model_data")
    shutil.copy(data / manifest["index"]["file"], out / "data")
    shutil.copy(data / "manifest.json", out / "data")


def _counts(index: WebIndex) -> dict[str, int]:
    ids, n = np.unique(index._s["source"], return_counts=True)
    out: dict[str, int] = {}
    for i, c in zip(ids, n):
        key = index.manifest["sources"][i]["dataset"]
        out[key] = out.get(key, 0) + int(c)
    return dict(sorted(out.items(), key=lambda x: -x[1]))


def _from_dump(folder: Path) -> list[dict]:
    """vec.npy + pay.json, to rebuild the site without reading the search index again."""
    vectors = np.load(folder / "vec.npy", allow_pickle=False)
    return [{**p, "vector": v} for p, v in zip(json.loads((folder / "pay.json").read_text()), vectors, strict=True)]


def main() -> None:
    from .config import quiet_http_logs

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    p = argparse.ArgumentParser(prog="python -m app.web")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build")
    b.add_argument("--out", type=Path, default=Path("dist"))
    b.add_argument("--gates", type=Path, default=ROOT / "eval" / "gates.json")
    b.add_argument("--per-source", type=int, default=100)
    b.add_argument("--dump", type=Path, help="folder with vec.npy and pay.json instead of the search index")
    b.add_argument("--explain", default="", help="Explain Space, user/name (empty = no button)")
    a = p.parse_args()
    sys.exit(build(a.out, a.gates, a.per_source, a.dump, a.explain))


if __name__ == "__main__":
    main()
