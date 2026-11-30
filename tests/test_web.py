"""Site without a server: the exported index, and the JavaScript against the Python code.
No network and no models. The comparisons need Node (always present in the CI)."""
import json
import re
import shutil
import subprocess
from base64 import b64decode, b64encode
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from app import rag, web
from app.catalog import canonical, parents
from app.evidence import Calibration, Evidence, Vocabulary

DIM = 64
CAL = dict(with_vote=[-12, 1.5, 0.1, 6, 2, 0.3, 6], free=[-6, 2.5, 0.1, 0.2, 0.3, 0.1], confirmed=0.9, probable=0.5,
           confirmed_free=0.95, probable_free=0.6, rerank_alpha=0.03, model_key="fake")
LABELS = ["cat", "car", "cup cakes", "dog", "ragdoll", "samoyed", "audi tt rs 2012", "audi tt rs coupe 2008", "beach",
          "t-shirt", "glass", "chair", "lamp", "Ünïcode tree".lower()]
rng = np.random.default_rng(7)
CENTER = {x: rng.normal(size=DIM) for x in [*LABELS, "pliers", "other"]}


def unit(v):
    return (np.asarray(v) / np.linalg.norm(v)).astype(np.float32)


class FakeEmbedder:
    key = "fake"

    def text_for_image(self, text):
        return unit(CENTER[text.removeprefix("a photo of a ")] + 0.5).tolist()


def references(n=400):
    r, out = np.random.default_rng(3), []
    for i in range(n):
        labels = list(dict.fromkeys(str(x) for x in r.choice([x for x in [*LABELS, "pliers"] if x != "car"], size=r.integers(1, 4))))
        v = unit(sum(CENTER[x] for x in labels) + r.normal(size=DIM) * 0.8)
        coco = i % 3 > 0
        out.append({"source_id": f"hf:own/{'coco' if coco else 'a-b_c.d'}/{'default' if coco else 'v0.2'}/train/{i * 7}",
                    "dataset": "coco" if coco else "websight", "category": "object_photo" if coco else "screenshot",
                    "labels": labels, "vector": v})
    return out


@pytest.fixture(scope="module")
def site(tmp_path_factory):
    folder = tmp_path_factory.mktemp("site")
    vocabulary = Vocabulary(LABELS, np.array([FakeEmbedder().text_for_image(x) for x in LABELS]),
                            {"ragdoll": {"cat"}, "samoyed": {"dog"}, "audi tt rs 2012": {"car"}, "audi tt rs coupe 2008": {"car"}})
    web.save(folder, references(), vocabulary, FakeEmbedder(), {**CAL, "info": {"x": 1}}, dim=32)
    return folder


@pytest.fixture(scope="module")
def index(site):
    return web.WebIndex(site, FakeEmbedder())


def evidence(index, v):
    cal = Calibration(**{k: tuple(x) if isinstance(x, list) else x for k, x in CAL.items()})
    return Evidence(v, index.neighbors(v), index._vocabulary, cal, index.embedder)


def queries():
    r = np.random.default_rng(11)
    near = [unit(CENTER[x] + r.normal(size=DIM) * s + t) for x in CENTER for s, t in ((0.1, 0), (0.5, 0.2), (1.2, 0.5))]
    return near + [unit(r.normal(size=DIM)) for _ in range(10)]


needs_node = pytest.mark.skipif(not shutil.which("node"), reason="Node is not installed")


def node(site, **cases):
    script = Path(__file__).parent / "web_parity.mjs"
    r = subprocess.run(["node", str(script), str(site)], input=json.dumps(cases), capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    return json.loads(r.stdout)


def test_compression_keeps_the_similarities(site, index):
    refs = web._ordered(references())
    packed = web.compress(np.stack([r["vector"] for r in refs]), DIM)
    q = queries()[0]
    c = q - packed["mean"]
    got = packed["codes"] @ (packed["scale"] * (packed["basis"].T @ c)) + packed["bias"] + c @ packed["mean"]
    assert np.abs(got - np.stack([r["vector"] for r in refs]) @ q).max() < 0.03


def test_the_export_is_reproducible_and_loses_no_reference(site, index, tmp_path):
    m = json.loads((site / "manifest.json").read_text())
    voc = index._vocabulary
    again = web.save(tmp_path, list(reversed(references())), voc, FakeEmbedder(), CAL, dim=32)
    assert again["index"]["file"] == m["index"]["file"]
    assert "info" not in m["calibration"]
    got = {(p["source_id"], tuple(p["labels"]), p["dataset"], p["category"])
           for p in (index._payload(i, 0.0) for i in range(index.count()))}
    assert got == {(r["source_id"], tuple(r["labels"]), r["dataset"], r["category"]) for r in references()}


def test_neighbors_and_similarity_agree(index):
    q = queries()[0]
    hits = index.neighbors(q, 5)
    assert [h["similarity"] for h in hits] == sorted((h["similarity"] for h in hits), reverse=True)
    assert index.similarity(hits[2]["source_id"], q) == pytest.approx(hits[2]["similarity"])
    assert index.similarity("hf:unknown/x/y/z/1", q) == 0.0
    assert hits[0]["link"].startswith("https://huggingface.co/datasets/own/")


def test_another_model_is_refused(site):
    other = FakeEmbedder()
    other.key = "another"
    with pytest.raises(RuntimeError, match="other models"):
        web.WebIndex(site, other)


def test_labels_outside_the_vocabulary_keep_their_text_vector(site):
    m = json.loads((site / "manifest.json").read_text())
    assert m["labels"][m["vocabulary"]:] == ["pliers"]


def test_empty_index_is_not_exported(tmp_path):
    with pytest.raises(ValueError):
        web.save(tmp_path, [], Vocabulary(LABELS, np.zeros((len(LABELS), DIM))), FakeEmbedder(), CAL)


def same(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            same(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            same(x, y, f"{path}[{i}]")
    elif isinstance(a, float):
        assert a == pytest.approx(b, abs=0.011 if "_z" in path else 2e-3), path
    else:
        assert a == b, path


@needs_node
def test_javascript_gives_the_same_answers(site, index):
    qs = queries()
    out = node(site, vectors=[q.tolist() for q in qs])
    statuses = set()
    for q, js, hits in zip(qs, out["results"], out["neighbors"]):
        ev = evidence(index, q)
        py = rag.evidence_result(ev, ev.rerank(ev.neighbors))
        statuses.add(py["identification_status"])
        same(json.loads(json.dumps(py)), js)
        assert [h["source_id"] for h in ev.neighbors] == [h["source_id"] for h in hits]
    assert statuses == {"confirmed", "probable", "unidentifiable"}, "the cases must cover every status"


@needs_node
def test_javascript_names_are_the_same(site, index):
    names = [*LABELS, "Cupcakes", "cup-cake", "glasses", "audi tt rs", "audi tt", "001.Black_footed", "a/b", "", "dogs", "bus"]
    out = node(site, names=names)
    assert out["canonical"] == [canonical(n) for n in names]
    assert out["families"] == [index._vocabulary.family(n) for n in names]


@needs_node
@pytest.mark.parametrize("w,h", [(224, 224), (64, 64), (640, 480), (333, 1001), (225, 223), (1500, 90), (100, 3000)])
def test_javascript_resizes_like_pillow(site, w, h):
    a = np.random.default_rng(w * h).integers(0, 256, (h, w, 4), dtype=np.uint8)
    a[..., 3] = 255
    a[: h // 2, :, 0] = np.linspace(0, 255, w).astype(np.uint8)
    js = node(site, images=[{"rgba": b64encode(a.tobytes()).decode(), "width": w, "height": h}])["resized"][0]
    py = np.asarray(Image.fromarray(a[..., :3]).resize((224, 224), Image.Resampling.BILINEAR))
    assert np.array_equal(np.frombuffer(b64decode(js), np.uint8).reshape(224, 224, 3), py)


@needs_node
def test_javascript_puts_white_behind_transparent_areas(site):
    a = np.zeros((64, 64, 4), dtype=np.uint8)
    js = node(site, images=[{"rgba": b64encode(a.tobytes()).decode(), "width": 64, "height": 64}])["resized"][0]
    assert set(b64decode(js)) == {255}


@needs_node
def test_search_by_name(site):
    out = node(site, queries=["cats", "pliers", "audi", "nonexistent", "  "])["search"]
    assert out[0]["labels"] == ["cat", "ragdoll"]
    assert len(out[0]["hits"]) == 6 and all({"cat", "ragdoll"} & set(h["labels"]) for h in out[0]["hits"])
    assert out[1]["labels"] == ["pliers"]
    assert len(out[2]["labels"]) == 2
    assert out[3] == {"labels": [], "total": 0, "hits": []} and out[4]["total"] == 0


def test_the_page_keeps_photos_on_the_device():
    """Only the Explain button may send a photo, and only the worker touches the data files."""
    folder = web.ROOT / "web"
    csp = (folder / "index.html").read_text()
    assert "default-src 'none'" in csp
    for name in ("core.js", "worker.js"):
        text = (folder / name).read_text()
        assert "http" not in text.replace("https://huggingface.co/datasets/", "") and "XMLHttpRequest" not in text
    assert parents  # the generic names come from the catalog, not from the page


def test_every_module_of_the_page_is_published():
    """A module that is imported but not in the list would only fail in production."""
    folder = web.ROOT / "web"
    text = "".join((folder / name).read_text() for name in web.PAGE_FILES)
    used = set(re.findall(r"""["'](?:\./)?([\w-]+\.(?:js|css))["']""", text))
    assert used <= set(web.PAGE_FILES) and {p.name for p in folder.iterdir()} == set(web.PAGE_FILES)
