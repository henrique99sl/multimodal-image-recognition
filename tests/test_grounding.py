"""Tests for the verification rules (no Ollama or PostgreSQL needed)."""
from app.ocr import OcrResult
from app.pipeline import ground, needs_review
from app.schemas import Category, IdStatus, VisualAnalysis


def make(**kw) -> VisualAnalysis:
    base = {
        "category": "electronic_component",
        "description": "A cylindrical component with colored bands.",
        "identification": "resistor",
        "identification_status": "confirmed",
        "objects": [{
            "name": "resistor",
            "identification_status": "confirmed",
            "visible_features": ["cylindrical shape", "color bands"],
            "model_or_part_number": None,
        }],
        "visible_features": ["color bands"],
        "image_quality": {"blurry": False, "incomplete": False},
    }
    base.update(kw)
    return VisualAnalysis.model_validate(base)


def test_confirmed_without_part_number_stays_confirmed():
    a = make()
    assert ground(a, OcrResult()) == []
    assert a.identification_status == IdStatus.confirmed
    assert not needs_review(a, Category.electronic_component, [])


def test_part_number_not_in_ocr_is_downgraded():
    a = make(objects=[{
        "name": "microcontroller", "identification_status": "confirmed",
        "visible_features": ["DIP package"], "model_or_part_number": "ATmega328P",
    }])
    checks = ground(a, OcrResult(text="ARDUINO\nUNO"))
    assert a.objects[0].identification_status == IdStatus.probable
    assert a.identification_status == IdStatus.probable
    assert checks and needs_review(a, Category.electronic_component, checks)


def test_part_number_found_in_ocr_is_kept():
    a = make(objects=[{
        "name": "microcontroller", "identification_status": "confirmed",
        "visible_features": ["DIP package"], "model_or_part_number": "ATMEGA328-P",
    }])
    assert ground(a, OcrResult(text="atmega 328p\n1842")) == []
    assert a.objects[0].identification_status == IdStatus.confirmed


def test_unknown_forces_unidentifiable():
    a = make(identification="unknown", objects=[])
    ground(a, OcrResult())
    assert a.identification_status == IdStatus.unidentifiable
    assert needs_review(a, Category.object_photo, [])


def test_blurry_needs_review():
    a = make(image_quality={"blurry": True, "incomplete": False})
    assert needs_review(a, Category.electronic_component, ground(a, OcrResult()))
