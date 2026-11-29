"""End-to-end test of analyse_file with a fake Vision LLM (no Ollama)."""
from PIL import Image

from app import pipeline
from app.schemas import Classification, VisualAnalysis


class FakeRouter:
    def __init__(self):
        self.calls = []

    def ask(self, prompt, jpeg, schema):
        self.calls.append(schema.__name__)
        if schema is Classification:
            return Classification(category="document", reason="page with text"), "fake"
        return VisualAnalysis.model_validate({
            "category": "document",
            "description": "An invoice.",
            "identification": "invoice",
            "identification_status": "confirmed",
            "visible_features": ["header", "table of amounts"],
            "image_quality": {"blurry": False, "incomplete": False},
        }), "fake"

    def second_opinion(self, *a):
        return None


def test_analyse_file(tmp_path):
    p = tmp_path / "doc.png"
    Image.new("RGBA", (400, 300), (255, 255, 255, 0)).save(p)
    r = FakeRouter()
    out = pipeline.analyse_file(p, r)
    assert r.calls == ["Classification", "VisualAnalysis"]
    assert out["category"].value == "document"
    assert out["route"] == ["ocr", "vision"]
    assert out["needs_review"] is False
