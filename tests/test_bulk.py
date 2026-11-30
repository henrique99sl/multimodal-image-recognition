"""Bulk ingestion with a fake reader, in-memory Qdrant and a fake database."""
import io
from contextlib import contextmanager
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient
from test_index import FakeEmbedder, vec

from app import bulk, db
from app.bulk import Block, Item, decode, spread
from app.catalog import Source, labels_of, normalize_label
from app.embeddings import VISUAL_DIM
from app.index import ImageIndex

A = Source("a", "org/a", "train", "object_photo", ("label",))
B = Source("b", "org/b", "train", "document", static_labels=("receipt",))


class Embedder(FakeEmbedder):
    def arrays(self, x):
        return [vec(str(float(a[0, 0, 0])), VISUAL_DIM) for a in x]


class Conn:
    def commit(self): ...


@pytest.fixture
def store(monkeypatch):
    st = {"items": {}, "progress": {}}

    @contextmanager
    def connect():
        yield Conn()

    monkeypatch.setattr(db, "connect", connect)
    monkeypatch.setattr(db, "reset_index", lambda c: None)
    monkeypatch.setattr(db, "kb_count", lambda c: len(st["items"]))
    monkeypatch.setattr(db, "kb_known", lambda c, shas: set(shas) & set(st["items"]))
    monkeypatch.setattr(db, "kb_insert", lambda c, d, rows, k: st["items"].update({s: i for i, s in rows}))
    monkeypatch.setattr(db, "kb_progress", lambda c: dict(st["progress"]))
    monkeypatch.setattr(db, "kb_set_progress", lambda c, d, n: st["progress"].update({d: n}))
    return st


class Reader:
    """Three blocks of 4 images per dataset; `broken` datasets fail."""

    def __init__(self, broken=()):
        self.broken, self.reads = broken, []

    def blocks(self, s):
        if s.key in self.broken:
            raise ConnectionError("down")
        return [Block("f", g, g * 4, 4) for g in range(3)], []

    def read(self, s, b):
        self.reads.append((s.key, b.group))
        out = []
        for i in range(4):
            n = b.first_row + i
            out.append(Item(f"hf:{s.dataset}/{n}", "https://x", ["thing"], f"{s.key}{n}",
                            np.full((3, 2, 2), n + (100 if s is B else 0), np.float32)))
        return out


def run(store, reader=None, target=1000, **kw):
    ix = ImageIndex(QdrantClient(":memory:"), Embedder())
    return ix, bulk.run(ix, target, 1, reader=reader or Reader(), catalog=[A, B], **kw)


def test_ingests_everything_and_saves_progress(store):
    ix, rep = run(store)
    assert (rep.added, rep.total, ix.count()) == (24, 24, 24)
    assert store["progress"] == {"a": 3, "b": 3} and rep.by_source == {"a": 12, "b": 12}


def test_resumes_where_it_stopped(store):
    run(store, target=8)
    done = dict(store["progress"])
    reader = Reader()
    run(store, reader)
    assert len(store["items"]) == 24 and store["progress"] == {"a": 3, "b": 3}
    assert len(reader.reads) == 6 - sum(done.values())


def test_stops_at_the_target(store):
    _, rep = run(store, target=8)
    assert rep.total == 8
    assert run(store, target=8)[1].blocks == 0


def test_a_broken_dataset_does_not_stop_the_others(store):
    _, rep = run(store, Reader(broken=("a",)))
    assert rep.added == 12 and "a: ConnectionError" in rep.messages[0]
    assert "a" not in store["progress"]  # left for the next run


def test_duplicates_and_invalid_images_are_skipped(store):
    class R(Reader):
        def read(self, s, b):
            items = super().read(s, b)
            items[1].sha256 = items[0].sha256
            items[2].array = None
            items[3].labels = []
            return items
    _, rep = run(store, R())
    assert (rep.added, rep.duplicates, rep.invalid) == (6, 6, 12)


def test_failed_qdrant_write_does_not_advance(store, monkeypatch):
    def boom(*a):
        raise ConnectionError("qdrant down")
    monkeypatch.setattr(ImageIndex, "add_references", boom)
    with pytest.raises(ConnectionError):
        run(store)
    assert store == {"items": {}, "progress": {}}


@pytest.mark.parametrize("n", [1, 2, 3, 37, 100, 1183])
def test_spread_visits_every_block_once(n):
    assert sorted(spread(i, n) for i in range(n)) == list(range(n))


def test_decode():
    buf = io.BytesIO()
    Image.new("RGB", (100, 80)).save(buf, format="PNG")
    it = decode(buf.getvalue(), Item("x", "l", ["a"]))
    assert it.array.shape == (3, 224, 224) and len(it.sha256) == 64
    assert "invalid" in decode(b"garbage", Item("x", "l", ["a"])).error
    small = io.BytesIO()
    Image.new("RGB", (10, 10)).save(small, format="PNG")
    assert decode(small.getvalue(), Item("x", "l", ["a"])).error == "too small"


def test_labels():
    cls = {"names": ["None", "Traffic_Light", "car"], "_type": "ClassLabel"}
    f = [{"name": "label", "type": cls}]
    assert labels_of(A, f, {"label": 1}) == ["traffic light"]
    assert labels_of(A, f, {"label": 99}) == []
    nested = Source("c", "x/y", "train", "object_photo", ("objects", "label"), static_labels=("photo",))
    for t in ({"label": {"feature": cls, "_type": "List"}}, {"label": [cls]}, {"feature": {"label": cls}, "_type": "Sequence"}):
        assert labels_of(nested, [{"name": "objects", "type": t}],
                         {"objects": {"label": [2, 0, 2, 1]}}) == ["photo", "car", "traffic light"]
    assert normalize_label("001.Black_footed_Albatross") == "black footed albatross"
    assert labels_of(B, [], {}) == ["receipt"]


def test_signed_urls_are_not_logged(caplog):
    import logging

    from app.config import quiet_http_logs
    quiet_http_logs()
    for name in ("httpx", "httpx2"):
        logging.getLogger(name).error("HTTP Request: https://cdn/x?Signature=secret")
    assert "Signature" not in caplog.text


def test_weighted_datasets_are_read_more_often_and_stop_when_exhausted(store):
    reader = Reader()
    ix = ImageIndex(QdrantClient(":memory:"), Embedder())
    heavy = replace(A, weight=2)
    rep = bulk.run(ix, 1000, 1, reader=reader, catalog=[heavy, B], ahead=1)
    assert [k for k, _ in reader.reads[:3]] == ["a", "a", "b"]
    assert rep.added == 24 and store["progress"] == {"a": 3, "b": 3}


def test_plan_reports_the_next_step_and_writes_nothing(store, monkeypatch):
    run(store, target=8)
    before = (dict(store["items"]), dict(store["progress"]))

    class R(Reader):
        def read(self, s, b, length=None):
            return super().read(s, b)
    out = bulk.plan(R(broken=("b",)), [A, B])
    assert out["total"] == 8 and "error" in out["sources"]["b"]
    assert out["sources"]["a"] == {"blocks_done": 1, "blocks": 3, "read": 4, "valid": 4, "new": 4}
    assert (store["items"], store["progress"]) == before


def test_read_only_refuses_every_index_write(store, monkeypatch):
    from app.config import settings
    from app.index import ReadOnly

    ix, _ = run(store)
    monkeypatch.setattr(settings, "read_only", True)
    assert ix.ensure() is False and ix.neighbors(vec("1.0", VISUAL_DIM), 1)  # reading still works
    for write in (lambda: ix.add_references([], []), lambda: ix.remove("x"), lambda: ix.add({}, []),
                  lambda: ix.sync(rebuild=True), lambda: bulk.run(ix, 999, 1, reader=Reader(), catalog=[
                      replace(A, key="new")]), lambda: ImageIndex(QdrantClient(":memory:"), Embedder()).ensure()):
        with pytest.raises(ReadOnly):
            write()
    assert ix.count() == 24
