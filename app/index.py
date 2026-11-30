"""Qdrant vector index, with search by text and by image (Phase 2).

One point per image, linked to its `source_id`, with up to four vectors:
  visual       the image (SigLIP2)
  description  identification, description, objects and features (E5)
  ocr          text read from the image (E5). Absent if OCR found no text
  lexical      sparse BM25 vector of the description, OCR text or dataset labels

There are two kinds of points: `analysis` (output of the Phase 1 model) and `reference`
(dataset images with ground-truth labels). Only references are used as evidence.

Results are *similar* images, not identifications: the status of each one
(confirmed/probable/unidentifiable) is always part of the result.
"""
from __future__ import annotations

import logging
import tempfile
import uuid
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Callable

from qdrant_client import QdrantClient, models as qm

from . import db, lexical, sources
from .config import settings
from .embeddings import TEXT_DIM, VISUAL_DIM, Embedder
from .imaging import validate

log = logging.getLogger(__name__)

VECTORS = {"visual": VISUAL_DIM, "description": TEXT_DIM, "ocr": TEXT_DIM}
FILTERS = {
    "category": qm.PayloadSchemaType.KEYWORD,
    "source": qm.PayloadSchemaType.KEYWORD,
    "identification_status": qm.PayloadSchemaType.KEYWORD,
    "needs_review": qm.PayloadSchemaType.BOOL,
    "kind": qm.PayloadSchemaType.KEYWORD,      # analysis (model output) | reference (dataset labels)
    "dataset": qm.PayloadSchemaType.KEYWORD,
    "labels": qm.PayloadSchemaType.KEYWORD,
}
SPARSE = "lexical"
RANKINGS = [*VECTORS, SPARSE]
RRF_K = 60
OCR_MAX_CHARS = 4000
CANDIDATES = 50  # per vector, before fusion
NAMESPACE = uuid.UUID("6f1d3c1e-5b0a-4c39-9a56-3f3a8c0f7d21")


class ReadOnly(RuntimeError):
    pass


def writable() -> None:
    if settings.read_only:
        raise ReadOnly("READ_ONLY is on: the index cannot be changed")


class NotIndexed(Exception):
    pass


@dataclass
class IndexReport:
    indexed: int = 0
    removed: int = 0
    errors: int = 0
    messages: list[str] | None = None
    running: bool = False

    def __post_init__(self):
        self.messages = self.messages or []


def point_id(source_id: str, kind: str = "analysis") -> str:
    """Qdrant only accepts integers or UUIDs: derive a stable UUID from the source_id. The same
    image may be both an analysis and a reference, and one must not overwrite the other."""
    return str(uuid.uuid5(NAMESPACE, source_id if kind == "reference" else f"{kind}:{source_id}"))


def description_text(result: dict) -> str:
    """Searchable text. Anything left unidentified is not included as if it were a name."""
    parts = []
    if result.get("identification_status") != "unidentifiable":
        parts.append(result.get("identification") or "")
    parts.append(result.get("description") or "")
    for o in result.get("objects") or []:
        if o.get("identification_status") == "unidentifiable":
            continue
        feats = ", ".join(o.get("visible_features") or [])
        parts.append(f"{o['name']}: {feats}" if feats else o["name"])
    parts.extend(result.get("visible_features") or [])
    return "\n".join(p.strip() for p in parts if p and p.strip())


def ocr_matches(query: str, ocr_text: str) -> bool:
    """Does the text read from the image share any word with the query?

    Only some images have OCR text, and the closest one always ranks first even when it
    is unrelated. Without this condition, fusion would favor any image containing text.
    """
    return bool(set(lexical.words(query)) & set(lexical.words(ocr_text)))


def sparse_vector(indices: list[int], values: list[float]) -> qm.SparseVector:
    return qm.SparseVector(indices=indices, values=values)


# Rescoring with the original vectors recovers what int8 quantization loses
SEARCH = qm.SearchParams(quantization=qm.QuantizationSearchParams(rescore=True, oversampling=2.0))


def build_filter(filters: dict | None, exclude_ids: list[str] | None = None) -> qm.Filter | None:
    must = [qm.FieldCondition(key=k, match=qm.MatchValue(value=v))
            for k, v in (filters or {}).items() if v is not None]
    unknown = set(filters or {}) - set(FILTERS)
    if unknown:
        raise ValueError(f"Unknown filters: {', '.join(sorted(unknown))}")
    must_not = [qm.HasIdCondition(has_id=exclude_ids)] if exclude_ids else None
    return qm.Filter(must=must or None, must_not=must_not) if must or must_not else None


def fuse(rankings: dict[str, list]) -> list[dict]:
    """Reciprocal Rank Fusion. Similarities from different models are not comparable with
    each other, so ranks are combined instead. Each result shows where it came from."""
    hits: dict[str, dict] = {}
    for vector, points in rankings.items():
        for rank, p in enumerate(points, 1):
            h = hits.setdefault(p.id, {"rank_score": 0.0, "matches": {}, **p.payload})
            h["rank_score"] += 1 / (RRF_K + rank)
            h["matches"][vector] = {"rank": rank, "similarity": round(p.score, 4)}
    out = sorted(hits.values(), key=lambda h: (-h["rank_score"], h["source_id"]))
    for h in out:
        h["rank_score"] = round(h["rank_score"], 5)
    return out


class ImageIndex:
    def __init__(self, client: QdrantClient, embedder, collection: str = "images") -> None:
        self.client, self.embedder, self.collection = client, embedder, collection

    # ------------------------------------------------------------ Collection

    def ensure(self, conn=None) -> bool:
        """Create the collection if missing. In that case the PostgreSQL state is no longer valid."""
        if self.client.collection_exists(self.collection):
            existing = self.client.get_collection(self.collection).config.params.vectors
            sizes = {k: v.size for k, v in existing.items()} if isinstance(existing, dict) else {}
            sparse = self.client.get_collection(self.collection).config.params.sparse_vectors or {}
            if sizes != VECTORS or SPARSE not in sparse:
                raise RuntimeError(
                    f"Collection '{self.collection}' has different vectors. Change QDRANT_COLLECTION.")
            return False
        writable()
        self.client.create_collection(self.collection, vectors_config={
            name: qm.VectorParams(size=dim, distance=qm.Distance.COSINE, on_disk=True)
            for name, dim in VECTORS.items()},
            sparse_vectors_config={SPARSE: qm.SparseVectorParams(modifier=qm.Modifier.IDF)},
            # int8 copies in RAM for the search, originals on disk for rescoring: this is what
            # fits hundreds of thousands of images in a free 1 GB cluster
            quantization_config=qm.ScalarQuantization(scalar=qm.ScalarQuantizationConfig(
                type=qm.ScalarType.INT8, quantile=0.99, always_ram=True)),
            on_disk_payload=True)
        for name, kind in FILTERS.items():
            self.client.create_payload_index(self.collection, name, kind)
        if conn is not None:
            db.reset_index(conn)
        return True

    def count(self) -> int:
        if not self.client.collection_exists(self.collection):
            return 0
        return self.client.count(self.collection).count

    # ------------------------------------------------------------ Writing

    def add(self, row: dict, visual: list[float]) -> None:
        """`row` is the `images` row plus `analysis_id` and `result` (Phase 1 JSON)."""
        writable()
        res = row["result"]
        vectors = {"visual": visual}
        if text := description_text(res):
            vectors["description"] = self.embedder.passage(text)
        if ocr := ((res.get("ocr") or {}).get("text") or "").strip():
            vectors["ocr"] = self.embedder.passage(ocr)
        vectors[SPARSE] = sparse_vector(*lexical.document(f"{description_text(res)} {ocr[:OCR_MAX_CHARS]}"))
        payload = {
            "kind": "analysis", "source_id": row["source_id"], "source": row["source"], "name": row["name"],
            "link": row["link"], "sha256": row["sha256"], "analysis_id": row["analysis_id"],
            "model_key": self.embedder.key, "ocr_text": ocr[:OCR_MAX_CHARS],
            **{k: res.get(k) for k in ("category", "identification", "identification_status",
                                       "description", "needs_review")},
        }
        self.client.upsert(self.collection, [
            qm.PointStruct(id=point_id(row["source_id"]), vector=vectors, payload=payload)], wait=True)

    def add_references(self, rows: list[dict], vectors: list[list[float]]) -> None:
        """Dataset images with ground-truth labels (no model output involved)."""
        writable()
        points = [qm.PointStruct(
            id=point_id(r["source_id"], "reference"),
            vector={"visual": v, SPARSE: sparse_vector(*lexical.document(" ".join(r["labels"])))},
            payload={"kind": "reference", "source": "hf", "model_key": self.embedder.key,
                     "identification": ", ".join(r["labels"]), "identification_status": None, **r},
        ) for r, v in zip(rows, vectors, strict=True)]
        self.client.upsert(self.collection, points, wait=True)

    def neighbors(self, visual: list[float], limit: int = 50, kind: str | None = "reference") -> list[dict]:
        """Closest images by visual vector, with their similarity."""
        flt = qm.Filter(
            must=[qm.FieldCondition(key="kind", match=qm.MatchValue(value=kind))] if kind else None)
        pts = self.client.query_points(self.collection, query=visual, using="visual", query_filter=flt,
                                       limit=limit, with_payload=True, search_params=SEARCH).points
        return [{**p.payload, "similarity": float(p.score)} for p in pts]

    def similarity(self, source_id: str, visual: list[float]) -> float:
        found = self.client.retrieve(self.collection, [point_id(source_id, "reference")], with_vectors=["visual"])
        v = found[0].vector.get("visual") if found else None
        return float(sum(a * b for a, b in zip(v, visual, strict=True))) if v else 0.0

    def remove(self, source_id: str) -> None:
        writable()
        self.client.delete(self.collection, qm.PointIdsList(points=[point_id(source_id)]), wait=True)

    def sync(self, limit: int | None = None, rebuild: bool = False, report: IndexReport | None = None,
             fetch: Callable[[dict], sources.SourceImage] = sources.refetchable) -> IndexReport:
        """Index what is missing. The image is fetched again from its source and then deleted."""
        report = report or IndexReport()
        with db.connect() as conn:
            if not self.ensure(conn) and rebuild:
                # Only the analyses: rebuilding the references would cost hours of downloads
                writable()
                self.client.delete(self.collection, qm.FilterSelector(filter=qm.Filter(
                    must=[qm.FieldCondition(key="kind", match=qm.MatchValue(value="analysis"))])), wait=True)
                db.reset_analyses_index(conn)
            conn.commit()
            for r in db.stale_indexed(conn):
                self.remove(r["source_id"])
                db.unmark_indexed(conn, r["id"])
                report.removed += 1
            conn.commit()
            for row in db.to_index(conn, self.embedder.key, limit):
                try:
                    visual = self._visual(row, fetch)
                    with conn.transaction():
                        self.add(row, visual)
                        db.mark_indexed(conn, row["id"], row["analysis_id"], row["sha256"], self.embedder.key)
                    report.indexed += 1
                except Exception as e:  # noqa: BLE001
                    log.warning("Could not index %s: %s", row["source_id"], e)
                    report.errors += 1
                    report.messages.append(f"{row['source_id']}: {e}")
                conn.commit()
        return report

    def _visual(self, row: dict, fetch) -> list[float]:
        with tempfile.TemporaryDirectory(prefix="idx_") as tmp:
            path = Path(tmp) / f"img{Path(row['name']).suffix.lower() or '.img'}"
            fetch(row).fetch(path)
            info = validate(path, settings.min_side_px, settings.max_file_mb)
            # If the dataset changed, the stored analysis belongs to a different image
            if info.sha256 != row["sha256"]:
                raise ValueError("the source image changed since it was analyzed; reprocess it first")
            return self.embedder.image(path)

    # ------------------------------------------------------------ Search

    def _search(self, vectors: dict[str, list[float]], limit: int, flt: qm.Filter | None,
                text: str = "") -> list[dict]:
        if not self.client.collection_exists(self.collection):
            return []
        n = max(limit, CANDIDATES)
        rankings = {
            name: self.client.query_points(self.collection, query=v, using=name, query_filter=flt,
                                           limit=n, with_payload=True,
                                           search_params=None if name == SPARSE else SEARCH).points
            for name, v in vectors.items()
        }
        if len(rankings) > 1 and "ocr" in rankings:
            rankings["ocr"] = [p for p in rankings["ocr"] if ocr_matches(text, p.payload.get("ocr_text") or "")]
        return fuse(rankings)[:limit]

    def search_text(self, text: str, limit: int = 10, filters: dict | None = None,
                    vectors: list[str] | None = None) -> list[dict]:
        """Hybrid search: dense (image, description, OCR) + lexical, or only the requested `vectors`."""
        names = vectors or RANKINGS
        if bad := set(names) - set(RANKINGS):
            raise ValueError(f"Unknown vectors: {', '.join(sorted(bad))}. Options: {', '.join(RANKINGS)}")
        if not text.strip():
            raise ValueError("The search text is empty")
        flt = build_filter(filters)
        q: dict[str, list[float]] = {}
        if "visual" in names:
            q["visual"] = self.embedder.text_for_image(text)
        if {"description", "ocr"} & set(names):
            e5 = self.embedder.query(text)
            q.update({n: e5 for n in ("description", "ocr") if n in names})
        if SPARSE in names:
            q[SPARSE] = sparse_vector(*lexical.query(text))
        return self._search(q, limit, flt, text)

    def search_image(self, path: Path, limit: int = 10, filters: dict | None = None) -> list[dict]:
        flt = build_filter(filters)
        return self._search({"visual": self.embedder.image(path)}, limit, flt)

    def similar(self, source_id: str, limit: int = 10, filters: dict | None = None) -> list[dict]:
        """Images similar to one already indexed (it is not downloaded again)."""
        ids = [point_id(source_id, k) for k in ("analysis", "reference")]
        found = self.client.collection_exists(self.collection) and self.client.retrieve(
            self.collection, ids, with_vectors=["visual"])
        if not found:
            raise NotIndexed(f"{source_id} is not indexed")
        flt = build_filter(filters, ids)
        return self._search({"visual": found[0].vector["visual"]}, limit, flt)


_index: ImageIndex | None = None
_lock = Lock()


def get_index() -> ImageIndex:
    global _index
    if not settings.qdrant_enabled:
        raise RuntimeError("Set QDRANT_URL in .env to use search")
    with _lock:
        if _index is None:
            client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key or None, timeout=30)
            _index = ImageIndex(client, Embedder(), settings.qdrant_collection)
        return _index
