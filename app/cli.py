"""Command line: python -m app.cli <command>"""
from __future__ import annotations

import argparse
import json
import logging
from pathlib import Path

from . import db, imaging, pipeline, sources
from .catalog import BY_KEY
from .config import quiet_http_logs, settings
from .schemas import Category, IdStatus


def _print_report(rep: pipeline.RunReport) -> None:
    keys = ("total", "processed", "skipped", "duplicates", "invalid", "errors", "needs_review", "indexed")
    print(json.dumps({k: getattr(rep, k) for k in keys}, indent=2))
    for m in rep.messages:
        print(" -", m)
    if settings.save_json:
        print(f"\nJSON results in {settings.results_dir}/")


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    p = argparse.ArgumentParser(prog="python -m app.cli")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("init-db", help="Create the PostgreSQL tables")

    # Hugging Face
    sub.add_parser("hf-check", help="Check that the suggested datasets are reachable")
    h = sub.add_parser("run-hf", help="Process images from public Hugging Face datasets")
    h.add_argument("--preset", default="mix", choices=[*sources.PRESETS, "mix"],
                   help="Suggested dataset, or 'mix' for a sample of all of them (default)")
    h.add_argument("--dataset", help="Any public dataset, e.g. rafaelpadilla/coco2017")
    h.add_argument("--config")
    h.add_argument("--split")
    h.add_argument("--image-column")
    h.add_argument("--offset", type=int, default=0, help="Starting row (to get different images)")
    h.add_argument("--limit", type=int, default=20)
    h.add_argument("--force", action="store_true")

    # Local folder
    rl = sub.add_parser("run-local", help="Process a local folder")
    rl.add_argument("folder", type=Path)
    rl.add_argument("--limit", type=int)
    rl.add_argument("--force", action="store_true")

    # Google Drive (optional)
    sub.add_parser("auth", help="[Drive] Authorize access (opens the browser)")
    ls = sub.add_parser("list-drive", help="[Drive] List the images in the folder")
    ls.add_argument("--folder")
    r = sub.add_parser("run-drive", help="[Drive] Process images from Google Drive")
    r.add_argument("--folder")
    r.add_argument("--limit", type=int)
    r.add_argument("--force", action="store_true")
    r.add_argument("--no-recursive", action="store_true")

    a1 = sub.add_parser("analyze", help="Analyze a file and print the JSON (no database needed)")
    a1.add_argument("file", type=Path)

    # Phase 2
    ix = sub.add_parser("index", help="Index in Qdrant the analyzed images that are missing")
    ix.add_argument("--limit", type=int)
    ix.add_argument("--dry-run", action="store_true", help="Show what would be indexed; writes nothing")
    ix.add_argument("--rebuild", action="store_true", help="Index every analysis again (references are kept)")
    st = sub.add_parser("search", help="Search by text")
    st.add_argument("text")
    st.add_argument("--vector", action="append", choices=["visual", "description", "ocr", "lexical"],
                    help="Restrict the vectors (repeatable). Uses all of them by default")
    si = sub.add_parser("search-image", help="Search by image (local file)")
    si.add_argument("file", type=Path)
    sm = sub.add_parser("similar", help="Images similar to one already indexed")
    sm.add_argument("source_id")
    for sp in (st, si, sm):
        sp.add_argument("--limit", type=int, default=10)
        sp.add_argument("--category", choices=[c.value for c in Category])
        sp.add_argument("--status", choices=[s.value for s in IdStatus])
        sp.add_argument("--source", choices=["hf", "drive", "local"])
        sp.add_argument("--needs-review", choices=["true", "false"])

    # Phase 3
    idf = sub.add_parser("identify", help="Identify an image with RAG")
    idf.add_argument("file", type=Path)
    idf.add_argument("--question", default="")
    idf.add_argument("--no-llm", action="store_true", help="Answer from the evidence alone")
    bk = sub.add_parser("bulk", help="Grow the reference knowledge base from public datasets (no LLM)")
    bk.add_argument("--target", type=int, default=settings.kb_target, help="Total number of references to reach")
    bk.add_argument("--minutes", type=float, default=60, help="Time budget")
    bk.add_argument("--dry-run", action="store_true", help="Show what would be ingested; writes nothing")
    bk.add_argument("--only", action="append", choices=list(BY_KEY), help="Restrict to a dataset (repeatable)")

    sub.add_parser("stats", help="Summary of what has been processed")

    a = p.parse_args()

    if a.cmd == "init-db":
        db.init_schema()
        print("Schema created.")
    elif a.cmd == "hf-check":
        for r in sources.hf_check():
            print(json.dumps(r, ensure_ascii=False))
    elif a.cmd == "run-hf":
        db.init_schema()
        if a.dataset:
            src = sources.hf_source(a.dataset, a.config, a.split, a.limit, a.offset, a.image_column)
        elif a.preset == "mix":
            src = sources.hf_preset_mix(a.limit, a.offset)
        else:
            pr = sources.PRESETS[a.preset]
            src = sources.hf_source(pr["dataset"], pr.get("config"), pr.get("split"), a.limit, a.offset)
        _print_report(pipeline.run(src, limit=a.limit, force=a.force))
    elif a.cmd == "run-local":
        db.init_schema()
        _print_report(pipeline.run(sources.local_source(a.folder), limit=a.limit, force=a.force))
    elif a.cmd == "auth":
        from . import drive
        drive.get_service()
        print(f"Authorized. Token saved to {settings.google_token_file}")
    elif a.cmd == "list-drive":
        from . import drive
        n = 0
        for f in drive.list_images(drive.get_service(), a.folder or settings.drive_folder_id, settings.drive_recursive):
            n += 1
            print(f"{f.id}  {f.mime_type:<12} {f.path}")
        print(f"\n{n} images")
    elif a.cmd == "run-drive":
        db.init_schema()
        src = sources.drive_source(a.folder, False if a.no_recursive else None)
        _print_report(pipeline.run(src, limit=a.limit, force=a.force))
    elif a.cmd == "analyze":
        from .vision import VisionRouter
        res = pipeline.analyse_upload(a.file.read_bytes(), a.file.name, VisionRouter())
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif a.cmd == "index" and a.dry_run:
        from .embeddings import MODEL_KEY
        settings.read_only = True
        with db.connect() as conn:
            pending = db.to_index(conn, MODEL_KEY, a.limit)
            print(json.dumps({"would_index": len(pending), "would_remove": len(db.stale_indexed(conn)),
                              "examples": [r["source_id"] for r in pending[:5]]}, indent=2))
    elif a.cmd == "index":
        from .index import get_index
        db.init_schema()
        rep = get_index().sync(limit=a.limit, rebuild=a.rebuild)
        print(json.dumps({"indexed": rep.indexed, "removed": rep.removed, "errors": rep.errors}, indent=2))
        for m in rep.messages:
            print(" -", m)
    elif a.cmd in ("search", "search-image", "similar"):
        from .index import NotIndexed, get_index
        filters = {"category": a.category, "identification_status": a.status, "source": a.source,
                   "needs_review": None if a.needs_review is None else a.needs_review == "true"}
        try:
            if a.cmd == "search":
                hits = get_index().search_text(a.text, a.limit, filters, a.vector)
            elif a.cmd == "search-image":
                imaging.validate(a.file, settings.min_side_px, settings.max_file_mb)
                hits = get_index().search_image(a.file, a.limit, filters)
            else:
                hits = get_index().similar(a.source_id, a.limit, filters)
        except (NotIndexed, ValueError, RuntimeError, OSError, imaging.InvalidImage) as e:
            p.exit(1, f"{e}\n")
        print(json.dumps(hits, indent=2, ensure_ascii=False))
    elif a.cmd == "identify":
        from . import rag
        from .index import get_index
        from .vision import VisionError, VisionRouter
        router = None
        if not a.no_llm:
            try:
                router = VisionRouter()
            except VisionError as e:
                logging.warning("%s. Answering from the evidence alone.", e)
        try:
            res = rag.identify_bytes(get_index(), a.file.read_bytes(), router, a.question)
        except (RuntimeError, OSError, imaging.InvalidImage) as e:
            p.exit(1, f"{e}\n")
        print(json.dumps(res, ensure_ascii=False, indent=2))
    elif a.cmd == "bulk" and a.dry_run:
        from . import bulk
        settings.read_only = True
        res = bulk.plan(catalog=[BY_KEY[k] for k in a.only] if a.only else None)
        print(json.dumps(res, indent=2))
        if all("error" in s for s in res["sources"].values()):
            p.exit(1, "No dataset could be read\n")
    elif a.cmd == "bulk":
        from . import bulk
        from .index import get_index
        db.init_schema()
        rep = bulk.run(get_index(), a.target, a.minutes, a.only)
        print(json.dumps(vars(rep), indent=2))
        if not rep.blocks and rep.messages and rep.total < a.target:
            p.exit(1, "Nothing could be ingested\n")
    elif a.cmd == "stats":
        with db.connect() as conn:
            print(json.dumps(db.stats(conn), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
