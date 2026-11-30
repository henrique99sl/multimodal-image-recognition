"""FastAPI API: single image analysis (app) + batch ingestion (pipeline)."""
from __future__ import annotations

import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock

from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, HTTPException, Query, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse
from pydantic import BaseModel

from . import db, pipeline, sources
from .config import quiet_http_logs, settings
from .imaging import InvalidImage, validate
from .ocr import resolve_backend
from .schemas import Category, IdStatus
from .security import rate_limit, require_admin
from .vision import VisionError, VisionRouter

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
quiet_http_logs()
log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"

_router: VisionRouter | None = None
_router_lock = Lock()


def get_router() -> VisionRouter:
    global _router
    with _router_lock:
        if _router is None:
            try:
                _router = VisionRouter()
            except VisionError as e:
                raise HTTPException(503, str(e)) from e
        return _router


@asynccontextmanager
async def lifespan(_app: FastAPI):
    if settings.db_enabled and not settings.read_only:
        try:
            db.init_schema()
        except Exception as e:  # noqa: BLE001
            log.warning("Could not connect to PostgreSQL: %s", e)
    else:
        log.info("No DATABASE_URL: /stats, /images and the batch endpoints are disabled")
    yield


_hidden = {"docs_url": None, "redoc_url": None, "openapi_url": None} if settings.public_site else {}
app = FastAPI(title="Multimodal Image Recognition — Phase 3", version="0.4.0", lifespan=lifespan, **_hidden)
_report = pipeline.RunReport()
_ingest_lock = Lock()


async def _read_upload(file: UploadFile) -> bytes:
    max_bytes = settings.max_file_mb * 1024 * 1024
    data = await file.read(max_bytes + 1)
    if len(data) > max_bytes:
        raise HTTPException(413, f"Image larger than {settings.max_file_mb} MB")
    return data


def require_db() -> None:
    if not settings.db_enabled:
        raise HTTPException(503, "This endpoint requires DATABASE_URL")


# ------------------------------------------------------------------ App

@app.get("/", include_in_schema=False)
def index():
    return FileResponse(STATIC / "index.html")


@app.post("/analyze", dependencies=[Depends(rate_limit)])
async def analyze(file: UploadFile = File(...)):
    """Analyze an uploaded image and return the structured JSON. Nothing is stored."""
    data = await _read_upload(file)
    router = await run_in_threadpool(get_router)
    try:
        # In another thread: analysis takes seconds and would block the whole API
        return await run_in_threadpool(pipeline.analyse_upload, data, file.filename or "upload.jpg", router)
    except InvalidImage as e:
        raise HTTPException(422, str(e)) from e
    except VisionError as e:
        raise HTTPException(502, str(e)) from e


@app.get("/livez")
def livez():
    """The process answers. Touches no service: it does not wake up the free database."""
    return {"status": "ok", "identify": settings.qdrant_enabled}


@app.get("/health", dependencies=[Depends(rate_limit)])
def health():
    """Status of each service. The reasons go to the log: they can contain host names."""
    def state(name: str, check) -> str:
        try:
            return check()
        except Exception as e:  # noqa: BLE001
            log.warning("Health check of %s failed: %s", name, getattr(e, "detail", e))
            return "unavailable"

    def database() -> str:
        with db.connect() as conn:
            conn.execute("SELECT 1")
        return "ok"

    def vision() -> str:
        get_router()
        return "ok"

    return {
        "vision_backend": settings.vision_backend,
        "vision_fallback": settings.vision_fallback or None,
        "ocr_backend": resolve_backend(),
        "database": state("database", database) if settings.db_enabled else "disabled",
        "qdrant": state("qdrant", lambda: f"ok ({get_idx().count()} images)") if settings.qdrant_enabled else "disabled",
        "vision": "disabled" if settings.vision_backend == "none" else state("vision", vision),
    }


# ------------------------------------------------------------------ Ingestion

class IngestRequest(BaseModel):
    source: str = "hf"                 # hf | drive | local
    preset: str | None = "mix"         # hf: coco | cord | ai2d | websight | mix
    dataset: str | None = None         # hf: any public dataset (overrides the preset)
    config: str | None = None
    split: str | None = None
    offset: int = 0
    folder_id: str | None = None       # drive
    local_folder: str | None = None    # local
    limit: int | None = None
    force: bool = False


def _source(req: IngestRequest):
    limit = req.limit or settings.max_images
    if req.source == "hf":
        if req.dataset:
            return sources.hf_source(req.dataset, req.config, req.split, limit, req.offset)
        if req.preset in (None, "mix"):
            return sources.hf_preset_mix(limit, req.offset)
        p = sources.PRESETS.get(req.preset)
        if not p:
            raise HTTPException(400, f"Unknown preset. Options: {', '.join(sources.PRESETS)}, mix")
        return sources.hf_source(p["dataset"], p.get("config"), p.get("split"), limit, req.offset)
    if req.source == "drive":
        return sources.drive_source(req.folder_id)
    if req.source == "local" and req.local_folder:
        return sources.local_source(Path(req.local_folder))
    raise HTTPException(400, "source must be hf, drive or local (with local_folder)")


def _run(req: IngestRequest, source) -> None:
    global _report
    with _ingest_lock:
        try:
            pipeline.run(source, limit=req.limit, force=req.force, report=_report)
        except Exception as e:  # noqa: BLE001
            log.exception("Ingestion failed")
            _report.messages.append(f"error: {e}")
            _report.running = False


@app.post("/ingest", status_code=202, dependencies=[Depends(require_admin)])
def ingest(req: IngestRequest, background: BackgroundTasks):
    global _report
    require_db()
    if _report.running or _index_report["running"]:
        raise HTTPException(409, "An ingestion or indexing job is already running. See GET /ingest/status.")
    source = _source(req)
    _report = pipeline.RunReport(running=True)
    background.add_task(_run, req, source)
    return {"message": "Ingestion started", "status": "/ingest/status"}


@app.get("/ingest/status", dependencies=[Depends(rate_limit)])
def ingest_status():
    return _report


@app.get("/datasets")
def datasets():
    return sources.PRESETS


# ------------------------------------------------------------------ Search (Phase 2)

def get_idx():
    if not settings.qdrant_enabled:
        raise HTTPException(503, "Search requires QDRANT_URL")
    from .index import get_index
    return get_index()


def _search(fn, *args):
    from .index import NotIndexed
    try:
        return {"results": fn(*args)}
    except NotIndexed as e:
        raise HTTPException(404, str(e)) from e
    except (InvalidImage, ValueError) as e:
        raise HTTPException(422, str(e)) from e
    except Exception as e:  # noqa: BLE001
        log.exception("Search failed")
        raise HTTPException(503, "Search unavailable (Qdrant or embedding models)") from e


def search_filters(category: Category | None = None, identification_status: IdStatus | None = None,
                   source: str | None = None, needs_review: bool | None = None,
                   kind: str | None = None, dataset: str | None = None, label: str | None = None) -> dict:
    return {"category": category and category.value,
            "identification_status": identification_status and identification_status.value,
            "source": source, "needs_review": needs_review, "kind": kind, "dataset": dataset, "labels": label}


@app.get("/search", dependencies=[Depends(rate_limit)])
def search(q: str = Query(min_length=1, max_length=500), vector: list[str] | None = Query(None),
           limit: int = Query(10, ge=1, le=100), filters: dict = Depends(search_filters)):
    """Search by text. `vector` (repeatable) restricts it to visual, description or ocr."""
    return _search(get_idx().search_text, q, limit, filters, vector)


@app.post("/search/image", dependencies=[Depends(rate_limit)])
async def search_image(file: UploadFile = File(...), limit: int = Form(10, ge=1, le=100),
                       filters: dict = Depends(search_filters)):
    """Search by image. The uploaded image is not stored."""
    index = get_idx()
    data = await _read_upload(file)

    def run() -> dict:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "query.img"
            path.write_bytes(data)

            def go():
                validate(path, settings.min_side_px, settings.max_file_mb)
                return index.search_image(path, limit, filters)
            return _search(go)

    return await run_in_threadpool(run)


@app.post("/identify", dependencies=[Depends(rate_limit)])
async def identify(file: UploadFile = File(...), question: str = Form("", max_length=500)):
    """Identify an image with RAG: answer, evidence, cited references and abstention. Nothing is stored."""
    from . import rag

    index = get_idx()
    data = await _read_upload(file)

    def run() -> dict:
        try:
            router = get_router()
        except HTTPException:
            router = None  # no Vision LLM: the evidence alone still gives an answer
        try:
            return rag.identify_bytes(index, data, router, question)
        except InvalidImage as e:
            raise HTTPException(422, str(e)) from e
        except Exception as e:  # noqa: BLE001
            log.exception("Identification failed")
            raise HTTPException(503, "Identification unavailable (Qdrant or embedding models)") from e

    return await run_in_threadpool(run)


_index_report: dict = {"running": False}


def _run_index(limit: int | None, rebuild: bool) -> None:
    global _index_report
    with _ingest_lock:  # never at the same time as an ingestion
        try:
            r = get_idx().sync(limit=limit, rebuild=rebuild)
            _index_report = {"running": False, "indexed": r.indexed, "removed": r.removed,
                             "errors": r.errors, "messages": r.messages}
        except Exception as e:  # noqa: BLE001
            log.exception("Indexing failed")
            _index_report = {"running": False, "error": str(e)}


@app.post("/index", status_code=202, dependencies=[Depends(require_admin)])
def index_images(background: BackgroundTasks, limit: int | None = Query(None, ge=1), rebuild: bool = False):
    """Index in the background the analyzed images that are missing."""
    global _index_report
    require_db()
    get_idx()
    if _index_report["running"] or _report.running:
        raise HTTPException(409, "An ingestion or indexing job is already running.")
    _index_report = {"running": True}
    background.add_task(_run_index, limit, rebuild)
    return {"message": "Indexing started", "status": "/index/status"}


@app.get("/index/status", dependencies=[Depends(rate_limit)])
def index_status():
    return _index_report


# ------------------------------------------------------------------ Queries

@app.get("/stats", dependencies=[Depends(rate_limit)])
def stats():
    require_db()
    with db.connect() as conn:
        return db.stats(conn)


@app.get("/images", dependencies=[Depends(rate_limit)])
def list_images(
    source: str | None = None,
    status: str | None = None,
    category: str | None = None,
    needs_review: bool | None = None,
    limit: int = Query(50, le=500),
    offset: int = 0,
):
    require_db()
    with db.connect() as conn:
        return db.list_images(conn, status, category, needs_review, limit, offset, source)


@app.post("/images/{source_id:path}/reprocess", dependencies=[Depends(require_admin)])
def reprocess(source_id: str):
    require_db()
    with db.connect() as conn:
        row = db.get_image(conn, source_id)
        if not row:
            raise HTTPException(404, "Image not found")
        try:
            img = sources.refetchable(row)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(400, str(e)) from e
        pipeline.process_one(conn, img, get_router(), pipeline.RunReport(), force=True,
                             indexer=pipeline.make_indexer())
        conn.commit()
        return db.image_detail(conn, source_id)


@app.get("/images/{source_id:path}/similar", dependencies=[Depends(rate_limit)])
def similar(source_id: str, limit: int = Query(10, ge=1, le=100), filters: dict = Depends(search_filters)):
    """Images visually similar to one already indexed."""
    return _search(get_idx().similar, source_id, limit, filters)


@app.get("/images/{source_id:path}", dependencies=[Depends(rate_limit)])
def image_detail(source_id: str):
    require_db()
    with db.connect() as conn:
        img = db.image_detail(conn, source_id)
    if not img:
        raise HTTPException(404, "Image not found")
    return img
