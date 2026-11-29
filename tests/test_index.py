"""Index and search with in-memory Qdrant and fake embeddings (no network or models)."""
import hashlib
from contextlib import contextmanager, nullcontext

import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient

from app import db
from app.embeddings import TEXT_DIM, VISUAL_DIM, _unit, preprocess
from app.index import ImageIndex, IndexReport, NotIndexed, description_text, fuse, ocr_matches, point_id
from app.sources import SourceImage


def vec(seed: str, dim: int) -> list[float]:
    n = int(hashlib.sha256(seed.encode()).hexdigest()[:8], 16)
    return _unit(np.random.default_rng(n).normal(size=dim))


class FakeEmbedder:
    """Shared words give close vectors; images and text share the visual space."""
    key = "fake-v1"

    def _bag(self, text, dim):
        return _unit(sum(np.array(vec(w, dim)) for w in text.lower().replace(":", "").split()))

    def image(self, path):
        r, g, b = Image.open(path).convert("RGB").getpixel((0, 0))
        return self._bag({r: "red", g: "green", b: "blue"}[max(r, g, b)], VISUAL_DIM)

    def text_for_image(self, t):
        return self._bag(t, VISUAL_DIM)

    def passage(self, t):
        return self._bag(t, TEXT_DIM)

    query = passage


def row(i, color="red", category="object_photo", ident="car", ocr="", status="confirmed"):
    return {
        "id": i, "source_id": f"hf:x/y/default/val/{i}", "source": "hf", "name": f"{i}.png", "link": None,
        "sha256": f"sha{i}", "analysis_id": i * 10,
        "result": {"category": category, "identification": ident, "identification_status": status,
                   "description": color, "needs_review": False, "objects": [], "visible_features": [],
                   "ocr": {"text": ocr}},
    }


@pytest.fixture
def index():
    ix = ImageIndex(QdrantClient(":memory:"), FakeEmbedder())
    assert ix.ensure() is True
    assert ix.ensure() is False
    e = ix.embedder
    ix.add(row(1), e.text_for_image("red"))
    ix.add(row(2, "green", ident="plant"), e.text_for_image("green"))
    ix.add(row(3, "blue", category="document", ident="receipt", ocr="total 123"), e.text_for_image("blue"))
    return ix


def ids(hits):
    return [int(h["source_id"].rsplit("/", 1)[1]) for h in hits]


def test_add_is_idempotent_and_linked_to_source_id(index):
    index.add(row(1), index.embedder.text_for_image("red"))
    assert index.count() == 3
    p = index.client.retrieve("images", [point_id("hf:x/y/default/val/1")], with_vectors=True)[0]
    assert p.payload["source_id"] == "hf:x/y/default/val/1"
    assert set(p.vector) == {"visual", "description", "lexical"}  # no ocr vector without OCR text


def test_search_text_combines_vectors_and_reports_status(index):
    hit = index.search_text("green")[0]
    assert ids([hit]) == [2]
    assert hit["identification_status"] == "confirmed"
    assert hit["matches"]["visual"]["rank"] == 1


def test_ocr_only_counts_in_fusion_with_a_shared_word(index):
    assert all("ocr" not in h["matches"] for h in index.search_text("green"))
    hit = index.search_text("receipt total")[0]
    assert ids([hit]) == [3] and "ocr" in hit["matches"]
    assert ocr_matches("Café menu", "CAFE 2024")
    assert not ocr_matches("the photo with color", "the with 12")


def test_search_single_vector(index):
    assert ids(index.search_text("total 123", vectors=["ocr"])) == [3]


def test_filters(index):
    assert ids(index.search_text("red", filters={"category": "document"})) == [3]
    assert index.search_text("red", filters={"needs_review": True}) == []
    assert len(index.search_text("red", filters={"category": None})) == 3


@pytest.mark.parametrize("kw", [{"text": "  "}, {"text": "a", "vectors": ["x"]}, {"text": "a", "filters": {"x": 1}}])
def test_invalid_search(index, kw):
    with pytest.raises(ValueError):
        index.search_text(**kw)


def test_search_image(index, tmp_path):
    p = tmp_path / "q.png"
    Image.new("RGB", (100, 100), (0, 0, 255)).save(p)
    assert ids(index.search_image(p, limit=1)) == [3]


def test_similar_excludes_itself(index):
    assert set(ids(index.similar("hf:x/y/default/val/1"))) == {2, 3}
    with pytest.raises(NotIndexed):
        index.similar("hf:x/y/default/val/99")


def test_unidentifiable_names_are_not_indexed():
    r = row(1, ident="ATmega328P", status="unidentifiable")["result"]
    r["objects"] = [{"name": "chip", "identification_status": "unidentifiable", "visible_features": ["black"]},
                    {"name": "board", "identification_status": "probable", "visible_features": ["green"]}]
    assert description_text(r) == "red\nboard: green"


def test_wrong_collection_is_refused(index):
    index.client.delete_collection("images")
    from qdrant_client import models as qm
    index.client.create_collection("images", vectors_config={"visual": qm.VectorParams(size=3, distance="Cosine")})
    with pytest.raises(RuntimeError, match="QDRANT_COLLECTION"):
        index.ensure()


def test_fuse_prefers_agreement():
    class P:
        def __init__(self, i):
            self.id, self.score, self.payload = i, 0.5, {"source_id": i}
    hits = fuse({"visual": [P("a"), P("b")], "description": [P("b"), P("c")]})
    assert hits[0]["source_id"] == "b" and set(hits[0]["matches"]) == {"visual", "description"}


# ------------------------------------------------------------------ sync

class FakeConn:
    def commit(self): ...
    def transaction(self): return nullcontext()


@pytest.fixture
def fake_db(monkeypatch):
    state = {"pending": [], "stale": [], "marked": [], "unmarked": [], "reset": 0}

    @contextmanager
    def connect():
        yield FakeConn()

    monkeypatch.setattr(db, "connect", connect)
    monkeypatch.setattr(db, "to_index", lambda c, key, limit: state["pending"][:limit])
    monkeypatch.setattr(db, "stale_indexed", lambda c: state["stale"])
    monkeypatch.setattr(db, "mark_indexed", lambda c, *a: state["marked"].append(a))
    monkeypatch.setattr(db, "unmark_indexed", lambda c, i: state["unmarked"].append(i))
    monkeypatch.setattr(db, "reset_index", lambda c: state.update(reset=state["reset"] + 1))
    monkeypatch.setattr(db, "reset_analyses_index", lambda c: state.update(analyses_reset=True))
    return state


def fetcher(paths):
    def fetch(r):
        def copy(dest):
            paths.append(dest)
            Image.new("RGB", (100, 100), (255, 0, 0)).save(dest)
            return dest
        return SourceImage(source="hf", id=r["source_id"], name=r["name"], path="", fetch=copy)
    return fetch


def test_sync_indexes_and_deletes_the_image(fake_db, tmp_path):
    ref = tmp_path / "ref.png"
    Image.new("RGB", (100, 100), (255, 0, 0)).save(ref)
    r = {**row(1), "sha256": hashlib.sha256(ref.read_bytes()).hexdigest()}
    fake_db["pending"] = [r]
    ix, paths = ImageIndex(QdrantClient(":memory:"), FakeEmbedder()), []
    rep = ix.sync(fetch=fetcher(paths))
    assert (rep.indexed, rep.errors) == (1, 0)
    assert fake_db["reset"] == 1  # new collection: the old state is no longer valid
    assert fake_db["marked"] == [(1, 10, r["sha256"], "fake-v1")]
    assert paths and not paths[0].exists()


def test_sync_refuses_changed_image_and_removes_stale(fake_db, index):
    fake_db["pending"] = [row(4)]  # the sha256 does not match the fetched image
    fake_db["stale"] = [{"id": 1, "source_id": "hf:x/y/default/val/1"}]
    rep = index.sync(fetch=fetcher([]), report=IndexReport())
    assert (rep.indexed, rep.removed, rep.errors) == (0, 1, 1)
    assert "changed" in rep.messages[0]
    assert fake_db["marked"] == [] and fake_db["unmarked"] == [1]
    assert index.count() == 2


def test_rebuild_keeps_the_references(fake_db, index):
    index.add_references([reference(50, ["giraffe"])], [index.embedder.text_for_image("giraffe")])
    index.sync(rebuild=True)
    assert index.count() == 1 and fake_db["analyses_reset"] and fake_db["reset"] == 0


def reference(i, labels):
    return {"source_id": f"hf:x/y/default/train/{i}", "link": "https://x", "labels": labels, "sha256": f"r{i}",
            "dataset": "coco", "category": "object_photo"}


def test_an_analysis_and_a_reference_of_the_same_image_coexist(index):
    e, sid = index.embedder, "hf:x/y/default/val/1"
    index.add_references([{**reference(1, ["car"]), "source_id": sid}], [e.text_for_image("red")])
    index.add(row(1), e.text_for_image("red"))
    assert index.count() == 4
    assert [n["kind"] for n in index.neighbors(e.text_for_image("red"))] == ["reference"]
    assert sid not in [h["source_id"] for h in index.similar(sid)]
    index.remove(sid)  # removing the analysis keeps the reference
    assert len(index.neighbors(e.text_for_image("red"))) == 1


def test_references_are_searchable_and_filterable(index):
    e = index.embedder
    index.add_references([reference(50, ["giraffe", "tree"]), reference(51, ["boat"])],
                         [e.text_for_image("giraffe"), e.text_for_image("boat")])
    hit = index.search_text("giraffe")[0]
    assert ids([hit]) == [50] and {"visual", "lexical"} <= set(hit["matches"])
    assert hit["identification_status"] is None  # ground truth, not a model claim
    assert ids(index.search_text("x giraffe", filters={"labels": "boat"})) == [51]
    # Only references count as evidence: model output never supports itself
    n = index.neighbors(e.text_for_image("red"))
    assert {x["kind"] for x in n} == {"reference"}
    assert index.similarity("hf:x/y/default/train/51", e.text_for_image("boat")) == pytest.approx(1, abs=1e-3)
    assert index.similarity("hf:missing/y/default/train/1", e.text_for_image("boat")) == 0.0


# ------------------------------------------------------------------ embeddings

def test_preprocess_and_unit(tmp_path):
    p = tmp_path / "t.png"
    Image.new("RGBA", (300, 80), (0, 0, 0, 0)).save(p)
    x = preprocess(p)
    assert x.shape == (1, 3, 224, 224) and x.dtype == np.float32
    assert x.min() == x.max() == 1.0  # transparent becomes white
    with pytest.raises(ValueError):
        _unit(np.zeros(3))
