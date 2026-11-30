"""Phase 3: visual identification with retrieval-augmented generation.

query image -> OCR + embedding -> hybrid retrieval (visual + OCR/lexical) -> reranking
-> Vision LLM (original images, not just descriptions) -> evidence check -> answer or abstention

The LLM proposes names and cites references; it never decides the status. The status is
computed by `evidence` and by the deterministic Phase 1 rules. If no Vision LLM is available,
the answer is built from the evidence alone (`mode: "evidence_only"`).
"""
from __future__ import annotations

import io
import logging
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

from .catalog import normalize_label
from .config import settings
from .evidence import Evidence, Support, Vocabulary, load_calibration
from .imaging import to_jpeg, to_rgb, validate
from .index import ImageIndex
from .ocr import OcrResult, run_ocr
from .pipeline import ground
from .prompts import IDENTIFY
from .schemas import DetectedObject, IdStatus, RagAnswer, VisualAnalysis
from .vision import VisionError

log = logging.getLogger(__name__)
ORDER = [IdStatus.unidentifiable, IdStatus.probable, IdStatus.confirmed]
OCR_MAX_CHARS = 2000
REFERENCE_SIDE = 336
JUSTIFY_WITH = 10


def _weakest(*s: IdStatus) -> IdStatus:
    return min(s, key=ORDER.index)


def _vocabulary(index: ImageIndex) -> Vocabulary | None:
    if not hasattr(index, "_vocabulary"):
        index._vocabulary = Vocabulary.load(index.embedder.key)
    return index._vocabulary


def gather(index: ImageIndex, path: Path, visual: list[float] | None = None) -> Evidence:
    visual = visual or index.embedder.image(path)
    neighbors = index.neighbors(visual, limit=50)
    return Evidence(visual, neighbors, _vocabulary(index), load_calibration(index.embedder.key), index.embedder)


def _reference_jpeg(source_id: str) -> bytes | None:
    from .bulk import refetch

    try:
        with Image.open(io.BytesIO(refetch(source_id))) as im:
            im = to_rgb(im)
            im.thumbnail((REFERENCE_SIDE, REFERENCE_SIDE))
            out = io.BytesIO()
            im.save(out, format="JPEG", quality=85)
            return out.getvalue()
    except Exception as e:  # noqa: BLE001
        log.warning("Reference %s could not be fetched: %s", source_id, e)
        return None


def _describe(refs: list[dict]) -> str:
    if not refs:
        return "(no similar references found)"
    return "\n".join(f"[{r['ref']}] labels: {', '.join(r['labels'])} (image similarity {r['similarity']:.2f})"
                     for r in refs)


def _check(answer: RagAnswer, ev: Evidence, refs: list[dict], ocr: OcrResult) -> tuple[VisualAnalysis, list[dict], list[str]]:
    """Turn the LLM proposal into a verified analysis. Statuses can only come from the evidence."""
    checks: list[str] = []
    valid = {r["ref"]: r for r in refs}
    objects, supports = [], []
    for o in answer.objects:
        s = ev.support(o.name)
        cited = [r for r in dict.fromkeys(o.reference_ids) if r in valid]
        if len(cited) != len(set(o.reference_ids)):
            checks.append(f"{o.name}: cited references that were not provided; removed")
        status, notes = s.status, list(o.uncertainties)
        if status != IdStatus.unidentifiable and not o.visible_features:
            status = _weakest(status, IdStatus.probable)
            checks.append(f"{o.name}: no visible features; at most probable")
        if status == IdStatus.unidentifiable:
            notes.append("Not supported by the visual evidence")
        objects.append(DetectedObject(name=o.name, identification_status=status, uncertainties=notes,
                                      visible_features=o.visible_features,
                                      model_or_part_number=o.model_or_part_number))
        supports.append({**s.as_dict(), "name": o.name, "references": cited})

    # The overall identification may be a phrase ("giraffes in a zoo"): its own support counts,
    # or that of an object it names
    own = ev.support(answer.identification)
    words = f" {normalize_label(answer.identification)} "
    named = [o.identification_status for o in objects if f" {normalize_label(o.name)} " in words]
    status = max([own.status, *named], key=ORDER.index)
    if answer.abstain or normalize_label(answer.identification) in ("", "unknown"):
        status = IdStatus.unidentifiable
        if answer.abstain:
            checks.append("the model abstained")

    analysis = VisualAnalysis(
        category=answer.category, description=answer.description, visible_text=answer.visible_text,
        visible_features=answer.visible_features, objects=objects, uncertainties=answer.uncertainties,
        image_quality=answer.image_quality, identification=answer.identification, identification_status=status)
    checks += ground(analysis, ocr)
    if analysis.image_quality.blurry and analysis.identification_status == IdStatus.confirmed:
        analysis.identification_status = IdStatus.probable
        checks.append("blurry image; at most probable")
    supports.insert(0, {**own.as_dict(), "name": answer.identification, "references": []})
    return analysis, supports, checks


def _most_specific(found: list[Support], vocabulary: Vocabulary | None) -> Support:
    """The best supported label, or a kind of it ("samoyed" for "dog") with the same status.
    A more specific name that is less certain stays in the objects: it is not the answer."""
    best = found[0]
    parents = vocabulary.parents if vocabulary else {}
    return next((s for s in found if s.status == best.status and best.label in parents.get(s.label, ())), best)


def _more_specific(ev: Evidence, name: str) -> str | None:
    """A kind of the answer that is only likely: "bird" is confirmed, "house wren" is probable."""
    parents = ev.vocabulary.parents if ev.vocabulary else {}
    return next((s.label for s in ev.candidates() if s.status == IdStatus.probable and name in parents.get(s.label, ())), None)


def _category(ev: Evidence) -> str:
    """Category of most of the closest references; ambiguous without a clear majority."""
    top = [n.get("category") for n in ev.neighbors[:JUSTIFY_WITH]]
    best = max(set(top), key=top.count, default=None)
    return best if best and top.count(best) >= 0.6 * len(top) else "ambiguous"


def _justify(ev: Evidence, name: str) -> list[str]:
    """What the answer is based on, in numbers that were measured (nothing is generated)."""
    top = ev.neighbors[:JUSTIFY_WITH]
    s = ev.support(name)
    if not top or not s.label:
        return []
    names = {s.label, *(ev.vocabulary.family(s.label) if ev.vocabulary else [])}
    same = sum(bool(names & set(n.get("labels") or [])) for n in top)
    kind = " or a kind of it" if len(names) > 1 else ""
    out = [f"{same} of the {len(top)} most similar reference images are labeled '{s.label}'{kind}",
           f"The closest reference image has a visual similarity of {ev.top_similarity:.2f}"]
    if ev.vocabulary:
        out.append(f"The match between the image and the name is {s.z:.1f} standard deviations from the average name")
    return out


def _evidence_only(ev: Evidence) -> dict:
    found = [s for s in ev.candidates() if s.status != IdStatus.unidentifiable]
    main = _most_specific(found, ev.vocabulary) if found else None
    return {
        "category": _category(ev) if main else "ambiguous",
        "description": "", "identification": main.label if main else "unknown",
        "identification_status": (main.status if main else IdStatus.unidentifiable).value,
        "objects": [{"name": s.label, "identification_status": s.status.value, "visible_features": [],
                     "model_or_part_number": None, "uncertainties": []} for s in found],
        "visible_text": [], "visible_features": [], "uncertainties": [],
    }


def identify(index: ImageIndex, path: Path, router=None, question: str = "") -> dict:
    """Identify an already validated image. `router` None = evidence only."""
    t0 = time.perf_counter()
    ocr = run_ocr(path, settings.ocr_language_list)
    ev = gather(index, path)

    # Hybrid retrieval: what looks alike, plus what shares the text read from the image
    pool = {n["source_id"]: n for n in ev.neighbors}
    if ocr.text.strip():
        for h in index.search_text(ocr.text[:300], 20, {"kind": "reference"}, ["lexical"]):
            if h["source_id"] not in pool and h.get("labels"):
                sim = index.similarity(h["source_id"], ev.visual.tolist())
                pool[h["source_id"]] = {**h, "similarity": sim}
    refs = ev.rerank(list(pool.values()))
    for i, r in enumerate(refs, 1):
        r["ref"] = f"R{i}"

    result: dict = {"mode": "evidence_only", "model": None}
    supports: list[dict] = []
    checks: list[str] = []
    if router is not None:
        with ThreadPoolExecutor(4) as pool_:
            originals = list(pool_.map(_reference_jpeg, [r["source_id"] for r in refs[:settings.rag_reference_images]]))
        shown = [(r, j) for r, j in zip(refs, originals) if j]
        prompt = IDENTIFY.format(
            references=_describe(refs),
            shown=", ".join(f"image {i} = {r['ref']}" for i, (r, _) in enumerate(shown, 2)) or "none",
            candidates=", ".join(s.label for s in ev.candidates(6)) or "(none)",
            ocr_text=ocr.text[:OCR_MAX_CHARS] or "(no text detected)",
            question=question.strip()[:500] or "(none)")
        try:
            answer, model = router.ask(prompt, [to_jpeg(path, settings.vision_max_side), *(j for _, j in shown)], RagAnswer)
            analysis, supports, checks = _check(answer, ev, refs, ocr)
            result = {"mode": "rag", "model": model, **analysis.model_dump(mode="json")}
        except VisionError as e:
            log.warning("Vision LLM unavailable, answering from the evidence alone: %s", e)
            checks.append("Vision LLM unavailable: answer built from the evidence alone")
    if result["mode"] == "evidence_only":
        result.update(_evidence_only(ev))
    return {
        **_with_evidence(result, ev, refs, supports),
        "needs_review": result["identification_status"] != IdStatus.confirmed.value or bool(checks),
        "ocr": {"available": ocr.available, "engine": ocr.engine, "text": ocr.text, "n_lines": ocr.n_lines},
        "grounding_checks": checks,
        "duration_ms": int((time.perf_counter() - t0) * 1000),
    }


def _with_evidence(result: dict, ev: Evidence, refs: list[dict], supports: list[dict]) -> dict:
    """The answer plus everything it is based on. `web/core.js` returns the same structure."""
    status = IdStatus(result["identification_status"])
    best = next(iter(ev.candidates(1)), None)
    return {
        **result,
        "abstained": status == IdStatus.unidentifiable,
        "more_specific": None if status == IdStatus.unidentifiable else _more_specific(ev, result["identification"]),
        "justification": [] if status == IdStatus.unidentifiable else _justify(ev, result["identification"]),
        "calibrated": ev.calibration.usable and ev.vocabulary is not None,
        # What the evidence supports, even if the model named something else or abstained
        "best_supported": best.as_dict() if best and best.status != IdStatus.unidentifiable else None,
        "evidence": {"claims": supports, "candidates": [s.as_dict() for s in ev.candidates()],
                     "top_similarity": round(ev.top_similarity, 4)},
        "references": [{k: r.get(k) for k in ("ref", "source_id", "link", "labels", "dataset", "rerank_score")}
                       | {"similarity": round(r["similarity"], 4)} for r in refs],
    }


def evidence_result(ev: Evidence, refs: list[dict]) -> dict:
    """Answer without OCR nor LLM: what the site computes in the browser."""
    refs = [{**r, "ref": f"R{i}"} for i, r in enumerate(refs, 1)]
    return _with_evidence({"mode": "evidence_only", "model": None, **_evidence_only(ev)}, ev, refs, [])


def identify_bytes(index: ImageIndex, data: bytes, router=None, question: str = "") -> dict:
    with tempfile.TemporaryDirectory(prefix="rag_") as tmp:
        path = Path(tmp) / "query.img"
        path.write_bytes(data)
        validate(path, settings.min_side_px, settings.max_file_mb)
        return identify(index, path, router, question)
