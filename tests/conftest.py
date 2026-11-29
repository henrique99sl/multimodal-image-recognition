"""Isolate tests from the local .env: they never touch the real network, database or Qdrant."""
import pytest

from app.config import Settings, settings


@pytest.fixture(autouse=True)
def isolated_settings(monkeypatch, tmp_path):
    for name, f in Settings.model_fields.items():
        monkeypatch.setattr(settings, name, f.default)
    monkeypatch.setattr(settings, "data_dir", tmp_path / "data")
    monkeypatch.setattr(settings, "ocr_backend", "none")
    from app import security
    monkeypatch.setattr(security, "limiter", security.RateLimiter())
