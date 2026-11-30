"""RAG: evidence, verification of the LLM output, abstention (no network, models or LLM)."""
import numpy as np
import pytest
from PIL import Image
from qdrant_client import QdrantClient
from test_index import FakeEmbedder, reference, vec

from app import evidence, rag
from app.embeddings import VISUAL_DIM, _unit
from app.evidence import Calibration, Evidence, Vocabulary, vote
from app.index import ImageIndex
from app.schemas import IdStatus, RagAnswer
from app.vision import VisionError

LABELS = ["giraffe", "boat", "car", "dog", "chair", "lamp", "tree", "bottle"]
CAL = Calibration(with_vote=(-12, 1.5, 0, 6, 0, 0, 6), free=(-6, 2.5, 0, 0, 0, 0), confirmed=0.9, probable=0.5,
                  confirmed_free=0.95, probable_free=0.6, rerank_alpha=0.01, model_key="fake-v1")


class Embedder(FakeEmbedder):
    def image(self, path):
        r, g, b = Image.open(path).convert("RGB").getpixel((0, 0))
        return vec({255: "giraffe", 0: "boat"}.get(r, "nothing"), VISUAL_DIM)

    def text_for_image(self, t):
        return vec(t.removeprefix("a photo of a "), VISUAL_DIM)


@pytest.fixture
def index(monkeypatch):
    ix = ImageIndex(QdrantClient(":memory:"), Embedder())
    ix.ensure()
    for i, name in enumerate(["giraffe"] * 4 + ["boat"] * 4):
        noisy = _unit(np.array(vec(name, VISUAL_DIM)) + 0.02 * np.array(vec(f"n{i}", VISUAL_DIM)))
        ix.add_references([reference(i, [name])], [noisy])
    ix._vocabulary = Vocabulary(LABELS, np.array([vec(x, VISUAL_DIM) for x in LABELS]))
    monkeypatch.setattr(rag, "load_calibration", lambda key: CAL)
    monkeypatch.setattr(rag, "_reference_jpeg", lambda sid: b"jpeg")
    return ix


def photo(tmp_path, red=255):
    p = tmp_path / "q.png"
    Image.new("RGB", (100, 100), (red, 10, 10)).save(p)
    return p


def answer(**kw):
    return RagAnswer.model_validate({
        "category": "object_photo", "description": "A giraffe.", "visible_features": ["long neck"],
        "objects": [{"name": "giraffe", "visible_features": ["long neck"], "reference_ids": ["R1"]}],
        "image_quality": {"blurry": False, "incomplete": False},
        "identification": "giraffe", "abstain": False, **kw})


class Router:
    def __init__(self, a):
        self.a = a

    def ask(self, prompt, images, schema):
        self.prompt, self.images = prompt, images
        if isinstance(self.a, Exception):
            raise self.a
        return self.a, "fake"


def test_supported_identification_is_confirmed_with_references(index, tmp_path):
    r = Router(answer())
    out = rag.identify(index, photo(tmp_path), r, "which animal?")
    assert (out["mode"], out["identification_status"], out["abstained"]) == ("rag", "confirmed", False)
    assert out["evidence"]["claims"][1]["references"] == ["R1"]
    assert out["references"][0]["labels"] == ["giraffe"]
    assert len(r.images) == 3                               # the original image + 2 retrieved originals
    assert "which animal?" in r.prompt and "[R1] labels: giraffe" in r.prompt


def test_llm_cannot_confirm_what_the_evidence_does_not_support(index, tmp_path):
    a = answer(identification="dog", objects=[{"name": "dog", "visible_features": ["four legs"], "reference_ids": []}])
    out = rag.identify(index, photo(tmp_path), Router(a))
    assert out["identification_status"] == "unidentifiable" and out["abstained"] and out["needs_review"]
    assert out["objects"][0]["identification_status"] == "unidentifiable"


def test_model_abstention_is_respected(index, tmp_path):
    out = rag.identify(index, photo(tmp_path), Router(answer(abstain=True)))
    assert out["abstained"] and "the model abstained" in out["grounding_checks"]


def test_unknown_image_is_abstained(index, tmp_path):
    out = rag.identify(index, photo(tmp_path, red=100), Router(answer()))
    assert out["abstained"]


def test_invented_references_are_removed(index, tmp_path):
    a = answer(objects=[{"name": "giraffe", "visible_features": ["neck"], "reference_ids": ["R1", "R99"]}])
    out = rag.identify(index, photo(tmp_path), Router(a))
    assert out["evidence"]["claims"][1]["references"] == ["R1"]
    assert any("not provided" in c for c in out["grounding_checks"])


def test_no_visible_features_is_at_most_probable(index, tmp_path):
    a = answer(objects=[{"name": "giraffe", "visible_features": [], "reference_ids": []}], identification="unknown")
    out = rag.identify(index, photo(tmp_path), Router(a))
    assert out["objects"][0]["identification_status"] == "probable"


def test_blurry_is_at_most_probable(index, tmp_path):
    out = rag.identify(index, photo(tmp_path), Router(answer(image_quality={"blurry": True, "incomplete": False})))
    assert out["identification_status"] == "probable"


def test_part_number_rule_still_applies(index, tmp_path):
    a = answer(objects=[{"name": "giraffe", "visible_features": ["x"], "model_or_part_number": "ATmega328P"}])
    out = rag.identify(index, photo(tmp_path), Router(a))
    assert out["objects"][0]["identification_status"] == "probable"


def test_phrase_is_supported_by_the_object_it_names(index, tmp_path):
    out = rag.identify(index, photo(tmp_path), Router(answer(identification="Giraffe in a zoo")))
    assert out["identification_status"] == "confirmed"
    out = rag.identify(index, photo(tmp_path), Router(answer(identification="giraffes' rivals")))
    assert out["identification_status"] == "unidentifiable"  # a substring is not a word


@pytest.mark.parametrize("router", [None, Router(VisionError("down"))])
def test_evidence_only_without_llm(index, tmp_path, router):
    out = rag.identify(index, photo(tmp_path, red=0), router)
    assert (out["mode"], out["identification"], out["identification_status"]) == ("evidence_only", "boat", "confirmed")


def test_missing_reference_images_do_not_break_the_answer(index, tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "_reference_jpeg", lambda sid: None)
    r = Router(answer())
    assert rag.identify(index, photo(tmp_path), r)["identification_status"] == "confirmed"
    assert len(r.images) == 1


def test_empty_index_never_confirms(index, tmp_path):
    ix = ImageIndex(QdrantClient(":memory:"), Embedder())
    ix.ensure()
    ix._vocabulary = None
    out = rag.identify(ix, photo(tmp_path), Router(answer()))
    assert out["abstained"] and not out["calibrated"] and out["references"] == []


def test_uncalibrated_is_at_most_probable(index, tmp_path, monkeypatch):
    monkeypatch.setattr(rag, "load_calibration", lambda key: Calibration())
    out = rag.identify(index, photo(tmp_path), Router(answer()))
    assert out["identification_status"] == "probable" and not out["calibrated"]


def test_calibration_of_other_models_is_ignored(tmp_path, monkeypatch):
    monkeypatch.setattr(evidence, "DATA", tmp_path)
    (tmp_path / "calibration.json").write_text('{"model_key": "other", "with_vote": [1,1,1,1,1,1,1], "free": [1,1,1,1,1,1]}')
    evidence.load_calibration.cache_clear()
    assert not evidence.load_calibration("mine").usable
    evidence.load_calibration.cache_clear()
    v = Vocabulary(["a"], np.ones((1, 4)))
    v.save("other", tmp_path / "v.npz")
    assert Vocabulary.load("mine", tmp_path / "v.npz") is None
    assert Vocabulary.load("other", tmp_path / "v.npz").labels == ["a"]


def test_vote_weighs_by_similarity():
    v = vote([{"similarity": 0.9, "labels": ["a"]}, {"similarity": 0.5, "labels": ["b", "c"]}])
    assert v["a"] > 0.99 and v["b"] == v["c"] < 0.01
    assert vote([]) == {}


def test_rerank_prefers_matching_labels_and_diversity():
    vocab = Vocabulary(LABELS, np.array([vec(x, VISUAL_DIM) for x in LABELS]))
    ev = Evidence(vec("giraffe", VISUAL_DIM), [], vocab, Calibration(rerank_alpha=0.1), Embedder())
    hits = [{"similarity": 0.60, "labels": ["boat"]}] + [{"similarity": 0.55, "labels": ["giraffe"]}] * 4
    out = ev.rerank(hits, 6)
    assert [h["labels"][0] for h in out] == ["giraffe", "giraffe", "boat"]


def test_generic_names_and_spellings_are_supported_by_their_kinds():
    labels = ["ragdoll", "siamese", "cat", "hot dog", "dog", "cup cakes", "audi tt 2012", "car", "boat"]
    v = Vocabulary(labels, np.array([vec(x, VISUAL_DIM) for x in labels]),
                   {"ragdoll": {"cat"}, "siamese": {"cat"}, "audi tt 2012": {"car"}})
    assert v.family("cat") == ["cat", "ragdoll", "siamese"] and v.family("cats") == v.family("cat")
    assert v.family("dog") == ["dog"]                 # "hot dog" is not a kind of dog
    assert v.family("cupcake") == ["cup cakes"] and v.family("audi tt") == ["audi tt 2012"]
    assert v.family("audi") == [] and v.family("submarine") == []
    hits = [{"similarity": 0.9, "labels": ["ragdoll"]}]
    ev = Evidence(vec("ragdoll", VISUAL_DIM), hits, v, CAL, Embedder())
    specific, general, wrong = (ev.features(x) for x in ("ragdoll", "cat", "dog"))
    assert general[4] > 0 and general[5] == specific[5] == 1 and general[3] > 0.9
    assert wrong[4] < 0 and wrong[5] == 0


def test_vocabulary_round_trip(tmp_path):
    v = Vocabulary(["ragdoll", "cat"], np.ones((2, 4)), {"ragdoll": {"cat"}})
    v.save("k", tmp_path / "v.npz")
    assert Vocabulary.load("k", tmp_path / "v.npz").family("cat") == ["cat", "ragdoll"]


def test_best_supported_is_reported_even_if_the_model_is_wrong(index, tmp_path):
    out = rag.identify(index, photo(tmp_path), Router(answer(identification="dog", objects=[])))
    assert out["abstained"] and out["best_supported"]["label"] == "giraffe"


def _support(label, status):
    return evidence.Support(label, 0.9, IdStatus(status), 1.0, 1.0, True)


def test_the_answer_is_the_most_specific_name_with_the_same_status():
    v = Vocabulary(LABELS, np.eye(len(LABELS)), {"samoyed": {"dog"}, "bombay": {"cat"}})
    pick = lambda *s: rag._most_specific([_support(*x) for x in s], v).label  # noqa: E731
    assert pick(("dog", "confirmed"), ("samoyed", "confirmed")) == "samoyed"
    assert pick(("dog", "confirmed"), ("samoyed", "probable")) == "dog"     # less certain: not the answer
    assert pick(("dog", "confirmed"), ("bombay", "confirmed")) == "dog"     # not a kind of dog
    assert rag._most_specific([_support("dog", "confirmed")], None).label == "dog"


def test_evidence_only_says_why(index, tmp_path):
    out = rag.identify(index, photo(tmp_path, red=0), None)
    assert out["category"] == "object_photo" and out["justification"][0].startswith("4 of the 8 ")
    out = rag.identify(index, photo(tmp_path, red=100), None)
    assert (out["abstained"], out["category"], out["justification"]) == (True, "ambiguous", [])


def test_generic_name_is_a_candidate_even_if_no_reference_has_it(index):
    """Birds labeled only by species: without a clear species, the answer can still be "bird"."""
    index._vocabulary = Vocabulary(LABELS, index._vocabulary.vectors, {"giraffe": {"tree"}})
    v = vec("giraffe", VISUAL_DIM)
    ev = Evidence(v, [{"similarity": 0.9, "labels": ["giraffe"]}], index._vocabulary, CAL, index.embedder)
    assert "tree" in [s.label for s in ev.candidates(50)] and "tree" not in ev.votes
