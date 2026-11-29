"""Phase 1 pipeline: source -> validation -> dedupe -> OCR -> classification -> Vision LLM -> PostgreSQL.

Images are processed in a temporary file and deleted right after
(KEEP_IMAGES=false), so the pipeline uses almost no disk space.
"""
from __future__ import annotations

import json
import logging
import mimetypes
import re
import tempfile
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import psycopg

from . import db
from .config import settings
from .imaging import InvalidImage, to_jpeg, validate
from .ocr import OcrResult, run_ocr
from .prompts import ANALYZE, CLASSIFY, ROUTE_INSTRUCTIONS
from .schemas import Category, Classification, IdStatus, VisualAnalysis
from .sources import SourceImage
from .vision import VisionError, VisionRouter

log = logging.getLogger(__name__)

# Routing by image type (what runs and in which order).
# "visual_embeddings" marks where visual similarity is the main evidence. In Phase 2
# every analyzed image gets a visual vector, so that search by image works.
ROUTES: dict[Category, list[str]] = {
    Category.document: ["ocr", "vision"],
    Category.screenshot: ["ocr", "vision"],
    Category.diagram: ["vision", "ocr"],
    Category.electronic_component: ["vision", "visual_embeddings"],
    Category.equipment: ["vision", "visual_embeddings"],
    Category.object_photo: ["vision", "visual_embeddings"],
    Category.ambiguous: ["vision", "human_review"],
}
OCR_MAX_CHARS = 4000


@dataclass
class RunReport:
    total: int = 0
    processed: int = 0
    skipped: int = 0
    duplicates: int = 0
    invalid: int = 0
    errors: int = 0
    needs_review: int = 0
    indexed: int = 0
    current: str | None = None
    running: bool = False
    started_at: str | None = None
    finished_at: str | None = None
    messages: list[str] = field(default_factory=list)


# ---------------------------------------------------------------- Verification

def _norm(s: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", s.upper())


def ground(analysis: VisualAnalysis, ocr: OcrResult) -> list[str]:
    """Deterministic rules that stop the model from turning hypotheses into certainties."""
    checks: list[str] = []
    ocr_norm = _norm(ocr.text)

    for obj in analysis.objects:
        ref = obj.model_or_part_number
        if ref and _norm(ref):
            if not ocr.available:
                obj.identification_status = IdStatus.probable if obj.identification_status == IdStatus.confirmed else obj.identification_status
                obj.uncertainties.append(f"Reference '{ref}' not verified (OCR unavailable)")
                checks.append(f"{obj.name}: reference '{ref}' not verified")
            elif _norm(ref) not in ocr_norm:
                if obj.identification_status == IdStatus.confirmed:
                    obj.identification_status = IdStatus.probable
                obj.uncertainties.append(f"Reference '{ref}' not found in the OCR text")
                checks.append(f"{obj.name}: reference '{ref}' not confirmed by OCR; downgraded to probable")

    # The model sometimes writes the status ("confirmed") instead of naming what it sees
    if analysis.identification.strip().lower() in {s.value for s in IdStatus}:
        checks.append(f"identification '{analysis.identification}' is a status, not a name; changed to unknown")
        analysis.identification = "unknown"

    if analysis.identification.strip().lower() in ("", "unknown"):
        if analysis.identification_status != IdStatus.unidentifiable:
            checks.append("identification 'unknown' with a status other than unidentifiable; corrected")
        analysis.identification_status = IdStatus.unidentifiable

    if analysis.identification_status == IdStatus.confirmed and analysis.objects and all(
        o.identification_status != IdStatus.confirmed for o in analysis.objects
    ):
        analysis.identification_status = IdStatus.probable
        checks.append("no confirmed object; overall status downgraded to probable")

    if analysis.identification_status == IdStatus.confirmed and not analysis.visible_features and not any(
        o.visible_features for o in analysis.objects
    ):
        analysis.identification_status = IdStatus.probable
        checks.append("confirmed without visible features; downgraded to probable")

    return checks


def needs_review(analysis: VisualAnalysis, category: Category, checks: list[str]) -> bool:
    return (
        category == Category.ambiguous
        or analysis.identification_status == IdStatus.unidentifiable
        or analysis.image_quality.blurry
        or analysis.image_quality.incomplete
        or bool(checks)
    )


# ---------------------------------------------------------------- Processing

def _safe(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s)[:150]


def _ext(img: SourceImage) -> str:
    return Path(img.name).suffix.lower() or mimetypes.guess_extension(img.mime_type or "") or ".img"


def analyse_file(path: Path, router: VisionRouter) -> dict:
    """OCR + classification + visual analysis of an already validated file."""
    t0 = time.perf_counter()
    ocr = run_ocr(path, settings.ocr_language_list)
    ocr.text = ocr.text.replace("\x00", "")  # PostgreSQL does not accept NUL
    jpeg = to_jpeg(path, settings.vision_max_side)

    # 1) Initial classification
    try:
        cls, cls_model = router.ask(CLASSIFY.format(ocr_hint=ocr.hint()), jpeg, Classification)
        category, reason, source = cls.category, cls.reason, "llm"
    except VisionError as e:
        log.warning("Classification failed: %s", e)
        category, reason, source, cls_model = Category.ambiguous, f"classification failed: {e}", "fallback", None

    # 2) Analysis routed by category
    route = ROUTES[category]
    ocr_text = ocr.text[:OCR_MAX_CHARS] if ocr.text else "(no text detected)"
    prompt = ANALYZE.format(
        route_instruction=ROUTE_INSTRUCTIONS[category.value],
        category=category.value,
        ocr_text=ocr_text,
    )
    analysis, model = router.ask(prompt, jpeg, VisualAnalysis)
    if category == Category.ambiguous or analysis.identification_status == IdStatus.unidentifiable:
        second = router.second_opinion(prompt, jpeg, VisualAnalysis)
        if second:
            analysis, model = second

    # The model may reclassify; the pre-classified category is kept as the official one
    if analysis.category != category:
        analysis.uncertainties.append(
            f"The model suggested category '{analysis.category.value}' in the detailed analysis"
        )
        analysis.category = category

    # 3) Evidence verification
    checks = ground(analysis, ocr)
    review = needs_review(analysis, category, checks)

    return {
        "category": category,
        "category_reason": reason,
        "category_source": source,
        "classification_model": cls_model,
        "route": route,
        "ocr": ocr,
        "analysis": analysis,
        "grounding_checks": checks,
        "needs_review": review,
        "model": model,
        "duration_ms": int((time.perf_counter() - t0) * 1000),
    }


def build_result(img: SourceImage, info, out: dict) -> dict:
    ocr: OcrResult = out["ocr"]
    analysis: VisualAnalysis = out["analysis"]
    return {
        "image_id": img.id,
        "source": img.source,
        "name": img.name,
        "path": img.path,
        "link": img.link,
        "sha256": info.sha256,
        "width": info.width,
        "height": info.height,
        "category": out["category"].value,
        "category_reason": out["category_reason"],
        "category_source": out["category_source"],
        "route": out["route"],
        "ocr": {"available": ocr.available, "engine": ocr.engine, "text": ocr.text,
                "coverage": round(ocr.coverage, 4), "n_lines": ocr.n_lines},
        **analysis.model_dump(mode="json", exclude={"category"}),
        "grounding_checks": out["grounding_checks"],
        "needs_review": out["needs_review"],
        "model": out["model"],
        "classification_model": out["classification_model"],
        "duration_ms": out["duration_ms"],
        "processed_at": datetime.now(timezone.utc).isoformat(),
    }


def analyse_upload(data: bytes, filename: str, router: VisionRouter) -> dict:
    """Analyze an uploaded image (/analyze endpoint). Nothing is stored."""
    suffix = Path(filename).suffix.lower() or ".jpg"
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"upload{suffix}"
        path.write_bytes(data)
        info = validate(path, settings.min_side_px, settings.max_file_mb)
        out = analyse_file(path, router)
    img = SourceImage(source="upload", id=f"upload:{info.sha256[:16]}", name=filename, path=filename)
    return build_result(img, info, out)


def process_one(conn, img: SourceImage, router: VisionRouter, report: RunReport, force: bool = False,
                indexer=None) -> None:
    existing = db.get_image(conn, img.id)
    if (
        existing
        and not force
        and existing["status"] in ("processed", "review", "duplicate", "invalid")
        and (img.checksum is None or existing["checksum"] == img.checksum)
    ):
        report.skipped += 1
        return

    row = db.upsert_image(
        conn, source=img.source, source_id=img.id, name=img.name, path=img.path, link=img.link,
        mime_type=img.mime_type, checksum=img.checksum, modified=img.modified,
        source_metadata={k: v for k, v in img.metadata.items() if k != "src"} or None, status="new", error=None,
    )

    # Temporary file (deleted at the end) or local cache if KEEP_IMAGES=true
    tmpdir = None
    if settings.keep_images:
        dest = settings.images_dir / f"{_safe(img.id)}{_ext(img)}"
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        tmpdir = tempfile.TemporaryDirectory(prefix="img_")
        dest = Path(tmpdir.name) / f"img{_ext(img)}"

    try:
        try:
            if img.fetch and (not dest.exists() or force or (existing and existing["checksum"] != img.checksum)):
                img.fetch(dest)
            elif not dest.exists():
                raise FileNotFoundError("no way to obtain the image")
        except Exception as e:  # noqa: BLE001
            db.set_status(conn, row["id"], "error", f"download failed: {e}")
            report.errors += 1
            return

        try:
            info = validate(dest, settings.min_side_px, settings.max_file_mb)
        except InvalidImage as e:
            db.set_status(conn, row["id"], "invalid", str(e))
            report.invalid += 1
            report.messages.append(f"{img.path}: invalid ({e})")
            return

        row = db.upsert_image(
            conn, source=img.source, source_id=img.id, name=img.name, sha256=info.sha256,
            width=info.width, height=info.height, size_bytes=info.size_bytes,
            local_path=str(dest) if settings.keep_images else None,
        )

        dup = db.find_by_sha(conn, info.sha256, img.id)
        if dup:
            db.set_status(conn, row["id"], "duplicate", duplicate_of=dup["source_id"])
            report.duplicates += 1
            return

        try:
            out = analyse_file(dest, router)
        except Exception as e:  # noqa: BLE001
            log.exception("Failed to analyze %s", img.path)
            db.set_status(conn, row["id"], "error", str(e))
            report.errors += 1
            return

        # Compute the visual vector now, while the image still exists on disk
        visual = None
        if indexer:
            try:
                visual = indexer.embedder.image(dest)
            except Exception as e:  # noqa: BLE001
                log.warning("Visual embedding failed for %s: %s", img.path, e)
    finally:
        if tmpdir:
            tmpdir.cleanup()

    ocr: OcrResult = out["ocr"]
    analysis: VisualAnalysis = out["analysis"]
    result = build_result(img, info, out)
    analysis_id = db.insert_analysis(
        conn, row["id"],
        category=out["category"].value,
        category_source=out["category_source"],
        route=out["route"],
        ocr_text=ocr.text,
        ocr_lines=ocr.lines,
        ocr_coverage=ocr.coverage,
        description=analysis.description,
        result=result,
        identification_status=analysis.identification_status.value,
        needs_review=out["needs_review"],
        model=out["model"],
        duration_ms=out["duration_ms"],
    )
    db.set_status(conn, row["id"], "review" if out["needs_review"] else "processed")

    if settings.save_json:
        settings.results_dir.mkdir(parents=True, exist_ok=True)
        (settings.results_dir / f"{_safe(img.id)}.json").write_text(json.dumps(result, ensure_ascii=False, indent=2))

    if indexer and visual is not None:
        # A Qdrant failure does not break ingestion: the image is left for the `index` command
        try:
            with conn.transaction():
                indexer.add({**row, "analysis_id": analysis_id, "result": result}, visual)
                db.mark_indexed(conn, row["id"], analysis_id, info.sha256, indexer.embedder.key)
            report.indexed += 1
        except Exception as e:  # noqa: BLE001
            log.warning("Indexing %s failed (run `index` later): %s", img.path, e)

    report.processed += 1
    report.needs_review += int(out["needs_review"])
    log.info(
        "%s -> %s / %s (%s, %d ms)%s",
        img.path, out["category"].value, analysis.identification_status.value, out["model"],
        out["duration_ms"], " [review]" if out["needs_review"] else "",
    )


def make_indexer():
    """Phase 2 indexer, or None if it is disabled or Qdrant does not respond."""
    if not (settings.qdrant_enabled and settings.index_on_ingest):
        return None
    try:
        from .index import get_index
        index = get_index()
        with db.connect() as conn:
            index.ensure(conn)
        return index
    except Exception as e:  # noqa: BLE001
        log.warning("Qdrant unavailable, images will not be indexed: %s", e)
        return None


def run(images: Iterable[SourceImage], limit: int | None = None, force: bool = False, report: RunReport | None = None) -> RunReport:
    report = report or RunReport()
    report.running = True
    report.started_at = datetime.now(timezone.utc).isoformat()
    try:
        if not settings.db_enabled:
            raise RuntimeError("Set DATABASE_URL in .env to process image batches")
        router = VisionRouter()
        indexer = make_indexer()
        limit = limit or settings.max_images
        with db.connect() as conn:
            for i, img in enumerate(images):
                if i >= limit:
                    report.messages.append(f"Limit of {limit} images reached")
                    break
                report.total += 1
                report.current = img.path
                try:
                    process_one(conn, img, router, report, force=force, indexer=indexer)
                    conn.commit()
                except psycopg.OperationalError:
                    raise  # connection lost: no point in continuing
                except Exception as e:  # noqa: BLE001
                    # One bad image must not stop the whole batch
                    log.exception("Unexpected failure on %s", img.path)
                    conn.rollback()
                    report.errors += 1
                    report.messages.append(f"{img.path}: {e}")
    finally:
        report.running = False
        report.current = None
        report.finished_at = datetime.now(timezone.utc).isoformat()
    return report
