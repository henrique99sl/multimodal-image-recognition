"""Free, local OCR.

- macOS: Apple Vision Framework (via ocrmac), fast on Apple Silicon.
- Linux / deploy: Tesseract (via pytesseract), installed in the Dockerfile.
"""
from __future__ import annotations

import io
import logging
import shutil
import sys
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from PIL import Image

from .config import settings
from .imaging import to_jpeg

log = logging.getLogger(__name__)

# Apple Vision uses codes like "en-US"; Tesseract uses "eng"
TESSERACT_LANGS = {"en": "eng", "es": "spa", "fr": "fra", "de": "deu", "it": "ita"}


@dataclass
class OcrResult:
    text: str = ""
    lines: list[dict] = field(default_factory=list)
    coverage: float = 0.0  # fraction of the image covered by text (0-1)
    available: bool = True
    engine: str | None = None

    @property
    def n_lines(self) -> int:
        return len(self.lines)

    def hint(self) -> str:
        if not self.available:
            return "OCR not available"
        if not self.lines:
            return "no text detected"
        return f"{self.n_lines} text lines covering {self.coverage:.0%} of the image"


def resolve_backend() -> str:
    b = settings.ocr_backend
    if b != "auto":
        return b
    if sys.platform == "darwin":
        try:
            import ocrmac  # noqa: F401
            return "apple"
        except ImportError:
            pass
    if shutil.which("tesseract"):
        return "tesseract"
    return "none"


def apple_languages(wanted: list[str], supported: list[str]) -> list[str]:
    """Replace each language with one Apple Vision accepts (e.g. en-IE -> en-US).

    A single unsupported language makes the whole OCR call fail."""
    out = []
    for lang in wanted:
        base = lang.split("-")[0].lower()
        match = lang if lang in supported else next((s for s in supported if s.split("-")[0] == base), None)
        if match:
            out.append(match)
        else:
            log.warning("Apple Vision does not support language %s; ignored", lang)
    return list(dict.fromkeys(out))


@lru_cache(maxsize=1)
def _apple_supported() -> list[str]:
    import Vision

    langs, err = Vision.VNRecognizeTextRequest.alloc().init().supportedRecognitionLanguagesAndReturnError_(None)
    if err:
        raise RuntimeError(f"Apple Vision: {err}")
    return [str(x) for x in langs]


def _apple(image: Image.Image, languages: list[str]) -> OcrResult:
    from ocrmac import ocrmac

    langs = apple_languages(languages, _apple_supported())
    raw = ocrmac.OCR(image, recognition_level="accurate", language_preference=langs or None).recognize()
    lines, area = [], 0.0
    for text, conf, bbox in raw:  # normalized bbox: (x, y, w, h)
        lines.append({"text": text, "confidence": round(float(conf), 3), "bbox": [round(v, 4) for v in bbox]})
        area += bbox[2] * bbox[3]
    return OcrResult("\n".join(l["text"] for l in lines), lines, min(area, 1.0), True, "apple_vision")


def _tesseract(image: Image.Image, languages: list[str]) -> OcrResult:
    import pytesseract

    langs = "+".join(dict.fromkeys(TESSERACT_LANGS.get(l.split("-")[0], "eng") for l in languages)) or "eng"
    d = pytesseract.image_to_data(image, lang=langs, output_type=pytesseract.Output.DICT)
    W, H = image.size
    groups: dict[tuple, dict] = {}
    for i, word in enumerate(d["text"]):
        conf = float(d["conf"][i])
        if not word.strip() or conf < 0:
            continue
        key = (d["block_num"][i], d["par_num"][i], d["line_num"][i])
        g = groups.setdefault(key, {"words": [], "confs": [], "box": [W, H, 0, 0]})
        g["words"].append(word)
        g["confs"].append(conf / 100)
        x, y, w, h = d["left"][i], d["top"][i], d["width"][i], d["height"][i]
        b = g["box"]
        b[0], b[1], b[2], b[3] = min(b[0], x), min(b[1], y), max(b[2], x + w), max(b[3], y + h)
    lines, area = [], 0.0
    for g in groups.values():
        x0, y0, x1, y1 = g["box"]
        bbox = [x0 / W, y0 / H, (x1 - x0) / W, (y1 - y0) / H]
        lines.append({
            "text": " ".join(g["words"]),
            "confidence": round(sum(g["confs"]) / len(g["confs"]), 3),
            "bbox": [round(v, 4) for v in bbox],
        })
        area += bbox[2] * bbox[3]
    return OcrResult("\n".join(l["text"] for l in lines), lines, min(area, 1.0), True, "tesseract")


def run_ocr(path: Path, languages: list[str]) -> OcrResult:
    backend = resolve_backend()
    if backend == "none":
        return OcrResult(available=False)
    image = Image.open(io.BytesIO(to_jpeg(path, max_side=3000)))
    try:
        return _apple(image, languages) if backend == "apple" else _tesseract(image, languages)
    except Exception as e:  # noqa: BLE001
        log.warning("OCR (%s) failed: %s", backend, e)
        return OcrResult(available=False, engine=backend)
