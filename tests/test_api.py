"""API with fake services."""
import io

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.config import settings
from app.index import NotIndexed


def png(size=(100, 100)):
    b = io.BytesIO()
    Image.new("RGB", size, "red").save(b, format="PNG")
    return b.getvalue()


class FakeIndex:
    def count(self):
        return 2

    def search_text(self, q, limit, filters, vectors):
        if vectors == ["x"]:
            raise ValueError("Unknown vectors: x")
        return [{"q": q, "limit": limit, "filters": filters}]

    def search_image(self, path, limit, filters):
        return [{"exists": path.exists(), "limit": limit, "category": filters["category"]}]

    def similar(self, source_id, limit, filters):
        if source_id.endswith("/9"):
            raise NotIndexed("is not indexed")
        return [{"source_id": source_id}]


@pytest.fixture
def client():
    return TestClient(main.app)


@pytest.fixture
def search(client, monkeypatch):
    monkeypatch.setattr(main, "get_idx", lambda: FakeIndex())
    return client


def test_search_disabled(client):
    assert client.get("/search", params={"q": "a"}).status_code == 503


def test_search_text(search):
    r = search.get("/search", params={"q": "dog", "category": "document", "needs_review": "true"})
    assert r.json()["results"][0]["filters"] == {"category": "document", "identification_status": None,
                                                 "source": None, "needs_review": True,
                                                 "kind": None, "dataset": None, "labels": None}
    assert search.get("/search", params={"q": "a", "vector": "x"}).status_code == 422
    assert search.get("/search", params={"q": "a", "category": "x"}).status_code == 422
    assert search.get("/search", params={"q": ""}).status_code == 422


def test_search_image(search):
    r = search.post("/search/image?category=document", files={"file": ("a.png", png())}, data={"limit": 3})
    assert r.json()["results"] == [{"exists": True, "limit": 3, "category": "document"}]
    assert search.post("/search/image", files={"file": ("a.png", b"garbage")}).status_code == 422


def test_similar_with_slashes_in_id(search):
    assert search.get("/images/hf:x/y/default/val/1/similar").json()["results"] == [
        {"source_id": "hf:x/y/default/val/1"}]
    assert search.get("/images/hf:x/y/default/val/9/similar").status_code == 404


def test_unexpected_error_does_not_leak(search, monkeypatch):
    class Broken(FakeIndex):
        def search_text(self, *a):
            raise ConnectionError("secret")
    monkeypatch.setattr(main, "get_idx", lambda: Broken())
    r = search.get("/search", params={"q": "a"})
    assert r.status_code == 503 and "secret" not in r.text


def test_upload_limit(client, monkeypatch):
    monkeypatch.setattr(settings, "max_file_mb", 0)
    assert client.post("/analyze", files={"file": ("a.png", png())}).status_code == 413


@pytest.fixture
def local():
    return TestClient(main.app, client=("127.0.0.1", 5000), base_url="http://localhost:8000")


def test_index_needs_db(local):
    assert local.post("/index").status_code == 503


@pytest.mark.parametrize("path", ["/index", "/ingest", "/images/hf:a/b/c/d/1/reprocess"])
def test_write_endpoints_are_protected(client, local, monkeypatch, path):
    assert client.post(path, json={}).status_code == 403                      # remote, no key configured
    for headers in ({"origin": "https://evil.example"}, {"x-forwarded-for": "8.8.8.8"}, {"host": "evil.example"}):
        assert local.post(path, json={}, headers=headers).status_code == 403
    monkeypatch.setattr(settings, "admin_api_key", "k" * 32)
    assert client.post(path, json={}).status_code == 401
    assert local.post(path, json={}, headers={"x-api-key": "wrong"}).status_code == 401
    assert client.post(path, json={}, headers={"x-api-key": "k" * 32}).status_code == 503  # past the guard


def test_rate_limit(search, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 2)
    codes = [search.get("/search", params={"q": "a"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_forged_forwarded_ip_does_not_evade_the_limit(search, monkeypatch):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1)
    monkeypatch.setattr(settings, "trust_proxy", True)
    def call(fwd):
        return search.get("/search", params={"q": "a"}, headers={"x-forwarded-for": fwd}).status_code
    assert [call("1.1.1.1, 9.9.9.9"), call("2.2.2.2, 9.9.9.9"), call("1.1.1.1, 8.8.8.8")] == [200, 429, 200]


def test_identify(search, monkeypatch):
    from app import rag
    from app.imaging import InvalidImage

    seen = {}
    def fake(index, data, router, question):
        seen.update(router=router, question=question)
        if data == b"garbage":
            raise InvalidImage("not a valid image")
        return {"identification": "giraffe"}
    monkeypatch.setattr(rag, "identify_bytes", fake)
    def no_llm():
        raise main.HTTPException(503, "no model")
    monkeypatch.setattr(main, "get_router", no_llm)
    r = search.post("/identify", files={"file": ("a.png", png())}, data={"question": "animal?"})
    assert r.json() == {"identification": "giraffe"}
    assert seen == {"router": None, "question": "animal?"}  # without an LLM the evidence still answers
    assert search.post("/identify", files={"file": ("a.png", b"garbage")}).status_code == 422
    assert search.post("/identify", files={"file": ("a.png", png())}, data={"question": "x" * 501}).status_code == 422


def test_livez_touches_no_service(client, monkeypatch):
    monkeypatch.setattr(main.db, "connect", lambda: pytest.fail("database touched"))
    monkeypatch.setattr(main, "get_idx", lambda: pytest.fail("index touched"))
    assert client.get("/livez").json() == {"status": "ok", "identify": False}
    monkeypatch.setattr(settings, "qdrant_url", "http://x")
    assert client.get("/livez").json()["identify"] is True


def test_health_does_not_reveal_hosts(client, monkeypatch):
    def broken(*a):
        raise RuntimeError("could not connect to secret-host.example")
    monkeypatch.setattr(settings, "database_url", "postgresql://x")
    monkeypatch.setattr(settings, "qdrant_url", "http://x")
    monkeypatch.setattr(main.db, "connect", broken)
    monkeypatch.setattr(main, "get_idx", broken)
    monkeypatch.setattr(main, "get_router", broken)
    r = client.get("/health")
    assert r.status_code == 200 and "secret-host" not in r.text
    assert [r.json()[k] for k in ("database", "qdrant", "vision")] == ["unavailable"] * 3


def test_a_server_without_llm_never_creates_a_backend(client, monkeypatch):
    from app import vision
    monkeypatch.setattr(settings, "vision_backend", "none")
    monkeypatch.setattr(settings, "vision_fallback", "gemini")
    monkeypatch.setattr(settings, "gemini_api_key", "x" * 20)
    monkeypatch.setattr(vision, "make_backend", lambda name: pytest.fail("backend created"))
    with pytest.raises(vision.VisionError):
        vision.VisionRouter()
    assert client.get("/health").json()["vision"] == "disabled"


@pytest.mark.parametrize("path", ["/stats", "/images", "/images/hf:a/b/c/d/1", "/health", "/index/status"])
def test_read_endpoints_are_rate_limited(client, monkeypatch, path):
    monkeypatch.setattr(settings, "rate_limit_per_minute", 1)
    client.get(path)
    assert client.get(path).status_code == 429
