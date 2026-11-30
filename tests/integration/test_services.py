"""Real PostgreSQL and Qdrant (throwaway containers). Skipped unless TEST_DATABASE_URL and
TEST_QDRANT_URL are set, and refuses anything that is not local."""
import os
from urllib.parse import urlparse

import numpy as np
import pytest
from qdrant_client import QdrantClient

from app import bulk, db
from app.bulk import Block, Item
from app.catalog import Source
from app.config import settings
from app.embeddings import TEXT_DIM, VISUAL_DIM, _unit
from app.index import ImageIndex

PG, QD = os.environ.get("TEST_DATABASE_URL"), os.environ.get("TEST_QDRANT_URL")
pytestmark = pytest.mark.skipif(not (PG and QD), reason="needs TEST_DATABASE_URL and TEST_QDRANT_URL")
S = Source("itest", "org/x", "train", "object_photo", static_labels=("thing",))


class Embedder:
    key = "itest"

    def arrays(self, x):
        return [_unit(np.random.default_rng(int(a[0, 0, 0])).normal(size=VISUAL_DIM)) for a in x]

    def text_for_image(self, t):
        return _unit(np.random.default_rng(7).normal(size=VISUAL_DIM))

    def passage(self, t):
        return _unit(np.random.default_rng(1).normal(size=TEXT_DIM))

    query = passage


class Reader:
    def blocks(self, s):
        return [Block("f", g, g * 10, 10) for g in range(5)], []

    def read(self, s, b):
        return [Item(f"hf:org/x/default/train/{n}", "https://x", ["thing", f"label {n}"], f"{n:064x}",
                     np.full((3, 2, 2), n, np.float32)) for n in range(b.first_row, b.first_row + b.rows)]


@pytest.fixture
def index(monkeypatch):
    for url in (PG, QD):
        assert urlparse(url).hostname in ("localhost", "127.0.0.1"), "integration tests only run on local services"
    monkeypatch.setattr(settings, "database_url", PG)
    db.init_schema()
    with db.connect() as c:
        c.execute("TRUNCATE images, analyses, index_state, kb_items, kb_progress CASCADE")
    client = QdrantClient(url=QD)
    client.delete_collection("itest")
    yield ImageIndex(client, Embedder(), "itest")
    client.delete_collection("itest")


def test_bulk_ingestion_end_to_end(index):
    rep = bulk.run(index, 1000, 1, reader=Reader(), catalog=[S])
    assert (rep.added, index.count()) == (50, 50)
    again = bulk.run(index, 1000, 1, reader=Reader(), catalog=[S])
    assert (again.added, again.total) == (0, 50)
    with db.connect() as c:
        assert db.stats(c)["references_by_dataset"] == {"itest": 50}
        assert db.kb_progress(c) == {"itest": 5}
    v = index.embedder.arrays(np.full((1, 3, 2, 2), 33, np.float32))[0]
    n = index.neighbors(v, 5)
    assert n[0]["source_id"].endswith("/33") and n[0]["similarity"] > 0.99
    hits = index.search_text("label", 5, {"dataset": "itest"}, ["lexical"])
    assert len(hits) == 5


def test_duplicates_across_sources_are_rejected(index):
    bulk.run(index, 1000, 1, reader=Reader(), catalog=[S])
    other = Source("other", "org/y", "train", "object_photo", static_labels=("thing",))
    rep = bulk.run(index, 1000, 1, reader=Reader(), catalog=[other])
    assert (rep.added, rep.duplicates) == (0, 50)


def test_phase1_analysis_lifecycle(index):
    with db.connect() as c:
        row = db.upsert_image(c, source="hf", source_id="hf:a/b/c/d/1", name="1.png", path="p", link="l",
                              sha256="s1", status="processed", source_metadata={"k": 1})
        res = {"identification": "car", "identification_status": "confirmed", "description": "red car",
               "category": "object_photo", "needs_review": False, "objects": [], "ocr": {"text": "ABC"}}
        aid = db.insert_analysis(c, row["id"], category="object_photo", category_source="llm", route=["vision"],
                                 ocr_text="ABC", ocr_lines=[], ocr_coverage=0.1, description="red car", result=res,
                                 identification_status="confirmed", needs_review=False, model="m", duration_ms=1)
        index.ensure(c)
        pending = db.to_index(c, "itest")
        assert [p["analysis_id"] for p in pending] == [aid]
        index.add(pending[0], index.embedder.text_for_image("x"))
        db.mark_indexed(c, row["id"], aid, "s1", "itest")
        assert db.to_index(c, "itest") == [] and db.to_index(c, "other model")
        assert db.find_by_sha(c, "s1", "another")["source_id"] == "hf:a/b/c/d/1"
        db.set_status(c, row["id"], "duplicate")
        assert len(db.stale_indexed(c)) == 1 and db.find_by_sha(c, "s1", "another") is None
        assert db.image_detail(c, "hf:a/b/c/d/1")["analysis"]["id"] == aid
        assert len(db.list_images(c, None, "object_photo", False, 10, 0, "hf")) == 1


def test_collection_is_configured_for_scale(index):
    index.ensure()
    cfg = index.client.get_collection("itest").config
    assert cfg.quantization_config.scalar.always_ram and cfg.params.vectors["visual"].on_disk
    assert {"kind", "labels", "category"} <= set(index.client.get_collection("itest").payload_schema)


def test_read_only_is_enforced_by_postgres(index, monkeypatch):
    import psycopg

    monkeypatch.setattr(settings, "read_only", True)
    with db.connect() as c:
        assert db.kb_count(c) == 0 and db.kb_progress(c) == {}
    for write in (lambda c: db.kb_set_progress(c, "x", 1), lambda c: db.kb_insert(c, "x", [("a", "00")], "k"),
                  db.reset_index, lambda c: c.execute("CREATE TABLE should_not_exist (a int)")):
        with pytest.raises(psycopg.errors.ReadOnlySqlTransaction), db.connect() as c:
            write(c)
