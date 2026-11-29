"""Tests the Hugging Face source with mocked responses (no network)."""
import io

import httpx
from PIL import Image

from app import sources


def _png() -> bytes:
    b = io.BytesIO()
    Image.new("RGB", (200, 150), (0, 128, 0)).save(b, format="PNG")
    return b.getvalue()


def handler(request: httpx.Request) -> httpx.Response:
    if request.url.path == "/splits":
        return httpx.Response(200, json={"splits": [
            {"dataset": "x/y", "config": "default", "split": "train"},
            {"dataset": "x/y", "config": "default", "split": "validation"},
        ]})
    if request.url.path == "/rows":
        off = int(request.url.params["offset"])
        n = int(request.url.params["length"])
        rows = [{"row_idx": i, "row": {"image": {"src": f"https://cdn.test/{i}.png", "width": 200, "height": 150},
                                       "label": "car", "objects": {"category": [3, 1]}}, "truncated_cells": []}
                for i in range(off, min(off + n, 3))]
        return httpx.Response(200, json={
            "features": [{"feature_idx": 0, "name": "image", "type": {"_type": "Image"}},
                         {"feature_idx": 1, "name": "label", "type": {"_type": "Value"}}],
            "rows": rows, "num_rows_total": 3})
    return httpx.Response(404)


def test_hf_source(monkeypatch, tmp_path):
    monkeypatch.setattr(sources, "_hf_client",
                        lambda: httpx.Client(base_url=sources.DATASETS_SERVER, transport=httpx.MockTransport(handler)))
    monkeypatch.setattr(sources, "_download_url", lambda url, dest: (dest.write_bytes(_png()), dest)[1])

    imgs = list(sources.hf_source("x/y", limit=10))
    assert [i.id for i in imgs] == ["hf:x/y/default/validation/0", "hf:x/y/default/validation/1", "hf:x/y/default/validation/2"]
    first = imgs[0]
    assert first.source == "hf"
    assert first.metadata["labels"] == {"label": "car", "objects": {"category": [3, 1]}}
    assert "viewer/default/validation?row=0" in first.link
    dest = first.fetch(tmp_path / "a.png")
    assert dest.stat().st_size > 0

    assert len(list(sources.hf_source("x/y", limit=2))) == 2
    assert sources.hf_single("hf:x/y/default/validation/2").id == "hf:x/y/default/validation/2"
