"""Regressions found by running Phase 1 against real services."""
import json
from contextlib import contextmanager, nullcontext

import httpx
import pytest
from PIL import Image
from test_grounding import make
from test_pipeline_fake import FakeRouter

from app import db, pipeline, sources
from app.ocr import OcrResult, apple_languages
from app.schemas import IdStatus, VisualAnalysis, strict_schema
from app.sources import SourceImage
from app.vision import OllamaVision


def test_apple_ocr_replaces_unsupported_language():
    assert apple_languages(["es-MX", "en-US"], ["en-US", "es-ES"]) == ["es-ES", "en-US"]
    assert apple_languages(["xx-XX", "en-GB"], ["en-US"]) == ["en-US"]
    assert apple_languages(["en-GB", "en-US"], ["en-US"]) == ["en-US"]


@pytest.mark.parametrize("word", ["confirmed", "Probable", "unidentifiable"])
def test_status_word_is_not_an_identification(word):
    a = make(identification=word)
    assert ground(a) and a.identification == "unknown"
    assert a.identification_status == IdStatus.unidentifiable


def ground(a):
    return pipeline.ground(a, OcrResult())


def test_schema_sent_to_the_model_requires_evidence():
    s = strict_schema(VisualAnalysis)
    assert {"objects", "visible_features", "uncertainties"} <= set(s["required"])
    assert "model_or_part_number" in s["$defs"]["DetectedObject"]["required"]
    keys = list(s["properties"])
    assert keys.index("objects") < keys.index("identification") < keys.index("identification_status")


def test_ollama_payload():
    sent = {}

    def handler(req):
        sent.update(json.loads(req.content))
        return httpx.Response(200, json={"message": {"content": make().model_dump_json()}})

    o = OllamaVision()
    o.client = httpx.Client(base_url="http://o", transport=httpx.MockTransport(handler))
    assert o.ask("s", "p", b"x", VisualAnalysis).identification == "resistor"
    assert sent["options"]["num_predict"] > 0  # without a limit, a repetition loop only stopped at the timeout
    assert "objects" in sent["format"]["required"]


def client_returning(*statuses):
    it = iter(statuses)
    return httpx.Client(base_url="http://h", transport=httpx.MockTransport(
        lambda r: httpx.Response(next(it), json={"ok": 1})))


def test_hf_retries_temporary_errors_only(monkeypatch):
    waits = []
    monkeypatch.setattr(sources.time, "sleep", waits.append)
    assert sources._hf_get(client_returning(503, 429, 200), "/rows", {}) == {"ok": 1}
    assert len(waits) == 2
    with pytest.raises(httpx.HTTPStatusError):
        sources._hf_get(client_returning(404, 200), "/rows", {})
    with pytest.raises(httpx.HTTPStatusError):
        sources._hf_get(client_returning(*[503] * 4), "/rows", {})
    assert len(waits) == 5


# ------------------------------------------------------------------ Batch

class FakeConn:
    def __init__(self):
        self.rollbacks = 0

    def commit(self): ...

    def rollback(self):
        self.rollbacks += 1

    def transaction(self): return nullcontext()


@pytest.fixture
def batch(monkeypatch):
    conn = FakeConn()
    log = {"status": {}, "marked": [], "conn": conn}

    @contextmanager
    def connect():
        yield conn

    monkeypatch.setattr(pipeline.settings, "database_url", "postgresql://fake")
    monkeypatch.setattr(pipeline, "VisionRouter", FakeRouter)
    monkeypatch.setattr(db, "connect", connect)
    monkeypatch.setattr(db, "get_image", lambda *a: None)
    monkeypatch.setattr(db, "upsert_image", lambda c, **f: {"id": f["source_id"], "link": None, **f})
    monkeypatch.setattr(db, "find_by_sha", lambda *a: None)
    monkeypatch.setattr(db, "insert_analysis", lambda *a, **k: 7)
    monkeypatch.setattr(db, "set_status", lambda c, i, s, *a, **k: log["status"].update({i: s}))
    monkeypatch.setattr(db, "mark_indexed", lambda c, *a: log["marked"].append(a))
    return log


def img(i):
    return SourceImage(source="local", id=f"local:{i}", name=f"{i}.png", path=i,
                       fetch=lambda d: Image.new("RGB", (100, 100)).save(d))


class FakeIndexer:
    class embedder:
        key = "k"
        seen = []

        @classmethod
        def image(cls, path):
            assert path.exists()  # before the temporary file is deleted
            return [1.0]

    def __init__(self, fail=False):
        self.fail, self.rows = fail, []

    def add(self, row, visual):
        if self.fail:
            raise ConnectionError("qdrant is down")
        self.rows.append(row)


def test_ingestion_indexes_image(batch, monkeypatch):
    ix = FakeIndexer()
    monkeypatch.setattr(pipeline, "make_indexer", lambda: ix)
    rep = pipeline.run([img("a")])
    assert (rep.processed, rep.indexed) == (1, 1)
    assert ix.rows[0]["analysis_id"] == 7 and ix.rows[0]["result"]["identification"] == "invoice"
    assert batch["marked"][0][:2] == ("local:a", 7)


def test_qdrant_failure_does_not_lose_the_analysis(batch, monkeypatch):
    monkeypatch.setattr(pipeline, "make_indexer", lambda: FakeIndexer(fail=True))
    rep = pipeline.run([img("a")])
    assert (rep.processed, rep.indexed, rep.errors) == (1, 0, 0)
    assert batch["status"] == {"local:a": "processed"} and batch["marked"] == []


def test_one_bad_image_does_not_stop_the_batch(batch, monkeypatch):
    def insert(c, image_id, **k):
        if image_id == "local:a":
            raise ValueError("invalid data")
        return 7
    monkeypatch.setattr(db, "insert_analysis", insert)
    rep = pipeline.run([img("a"), img("b")])
    assert (rep.processed, rep.errors, batch["conn"].rollbacks) == (1, 1, 1)


def test_prompts_request_english_output():
    from app.prompts import ANALYZE, SYSTEM

    assert "in English" in SYSTEM and "in English" in ANALYZE
