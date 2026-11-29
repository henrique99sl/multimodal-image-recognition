"""PostgreSQL access (psycopg 3, no ORM)."""
from __future__ import annotations

from contextlib import contextmanager
from pathlib import Path
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg.types.json import Jsonb

from .config import settings

SCHEMA = Path(__file__).resolve().parent.parent / "sql" / "schema.sql"


@contextmanager
def connect():
    if not settings.db_enabled:
        raise RuntimeError("DATABASE_URL is not set")
    with psycopg.connect(settings.database_url, row_factory=dict_row) as conn:
        if settings.read_only:
            conn.read_only = True  # enforced by the server
        yield conn


def init_schema() -> None:
    with connect() as conn:
        conn.execute(SCHEMA.read_text())


def get_image(conn, source_id: str) -> dict | None:
    return conn.execute("SELECT * FROM images WHERE source_id = %s", (source_id,)).fetchone()


def upsert_image(conn, **fields: Any) -> dict:
    fields = {k: (Jsonb(v) if isinstance(v, (dict, list)) else v) for k, v in fields.items()}
    cols = list(fields)
    updates = ", ".join(f"{c} = EXCLUDED.{c}" for c in cols if c != "source_id")
    sql = (
        f"INSERT INTO images ({', '.join(cols)}) VALUES ({', '.join(['%s'] * len(cols))}) "
        f"ON CONFLICT (source_id) DO UPDATE SET {updates}, updated_at = now() RETURNING *"
    )
    return conn.execute(sql, [fields[c] for c in cols]).fetchone()


def set_status(conn, image_id: int, status: str, error: str | None = None, duplicate_of: str | None = None) -> None:
    conn.execute(
        "UPDATE images SET status = %s, error = %s, duplicate_of = %s, updated_at = now() WHERE id = %s",
        (status, error, duplicate_of, image_id),
    )


def find_by_sha(conn, sha256: str, exclude_source_id: str) -> dict | None:
    return conn.execute(
        "SELECT * FROM images WHERE sha256 = %s AND source_id <> %s "
        "AND status IN ('processed', 'review') ORDER BY id LIMIT 1",
        (sha256, exclude_source_id),
    ).fetchone()


def insert_analysis(conn, image_id: int, **f: Any) -> int:
    row = conn.execute(
        """INSERT INTO analyses (image_id, category, category_source, route, ocr_text, ocr_lines,
               ocr_coverage, description, result, identification_status, needs_review, model, duration_ms)
           VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s) RETURNING id""",
        (
            image_id, f["category"], f["category_source"], f["route"], f["ocr_text"],
            Jsonb(f["ocr_lines"]), f["ocr_coverage"], f["description"], Jsonb(f["result"]),
            f["identification_status"], f["needs_review"], f["model"], f["duration_ms"],
        ),
    ).fetchone()
    return row["id"]


# ------------------------------------------------- Indexing (Phase 2)

INDEXABLE = "('processed', 'review')"


def to_index(conn, model_key: str, limit: int | None = None) -> list[dict]:
    """Analyzed images whose index entry is missing or outdated (analysis, image or model)."""
    return conn.execute(
        f"""SELECT i.*, a.id AS analysis_id, a.category, a.identification_status, a.needs_review,
                   a.ocr_text, a.description, a.result
            FROM images i JOIN latest_analyses a ON a.image_id = i.id
            LEFT JOIN index_state s ON s.image_id = i.id
            WHERE i.status IN {INDEXABLE}
              AND (s.image_id IS NULL OR s.analysis_id <> a.id
                   OR s.sha256 IS DISTINCT FROM i.sha256 OR s.model_key <> %s)
            ORDER BY i.id LIMIT %s""",
        (model_key, limit),
    ).fetchall()


def mark_indexed(conn, image_id: int, analysis_id: int, sha256: str | None, model_key: str) -> None:
    conn.execute(
        """INSERT INTO index_state (image_id, analysis_id, sha256, model_key) VALUES (%s,%s,%s,%s)
           ON CONFLICT (image_id) DO UPDATE SET analysis_id = EXCLUDED.analysis_id,
               sha256 = EXCLUDED.sha256, model_key = EXCLUDED.model_key, indexed_at = now()""",
        (image_id, analysis_id, sha256, model_key),
    )


def stale_indexed(conn) -> list[dict]:
    """Indexed images that no longer qualify (they became duplicate or invalid)."""
    return conn.execute(
        "SELECT i.id, i.source_id FROM images i JOIN index_state s ON s.image_id = i.id "
        "WHERE i.status IN ('duplicate', 'invalid')"
    ).fetchall()


def unmark_indexed(conn, image_id: int) -> None:
    conn.execute("DELETE FROM index_state WHERE image_id = %s", (image_id,))


def reset_analyses_index(conn) -> None:
    conn.execute("DELETE FROM index_state")


def reset_index(conn) -> None:
    conn.execute("DELETE FROM index_state")
    conn.execute("DELETE FROM kb_items")
    conn.execute("DELETE FROM kb_progress")


# ------------------------------------------------- Reference knowledge base (Phase 3)

def kb_count(conn) -> int:
    return conn.execute("SELECT count(*) AS n FROM kb_items").fetchone()["n"]


def kb_known(conn, shas: list[str]) -> set[str]:
    rows = conn.execute("SELECT encode(sha256, 'hex') AS s FROM kb_items WHERE sha256 = ANY(%s)",
                        ([bytes.fromhex(s) for s in shas],)).fetchall()
    return {r["s"] for r in rows}


def kb_insert(conn, dataset: str, rows: list[tuple[str, str]], model_key: str) -> None:
    conn.execute(
        "INSERT INTO kb_items (source_id, sha256, dataset, model_key) "
        "SELECT u.i, u.s, %s, %s FROM unnest(%s::text[], %s::bytea[]) AS u(i, s) ON CONFLICT DO NOTHING",
        (dataset, model_key, [r[0] for r in rows], [bytes.fromhex(r[1]) for r in rows]),
    )


def kb_progress(conn) -> dict[str, int]:
    return {r["dataset"]: r["pages_done"] for r in conn.execute("SELECT * FROM kb_progress").fetchall()}


def kb_set_progress(conn, dataset: str, pages: int) -> None:
    conn.execute("INSERT INTO kb_progress (dataset, pages_done) VALUES (%s, %s) ON CONFLICT (dataset) "
                 "DO UPDATE SET pages_done = EXCLUDED.pages_done, updated_at = now()", (dataset, pages))


def list_images(conn, status: str | None, category: str | None, needs_review: bool | None,
                limit: int, offset: int, source: str | None = None):
    where, params = [], []
    if source:
        where.append("i.source = %s"); params.append(source)
    if status:
        where.append("i.status = %s"); params.append(status)
    if category:
        where.append("a.category = %s"); params.append(category)
    if needs_review is not None:
        where.append("a.needs_review = %s"); params.append(needs_review)
    sql = (
        "SELECT i.source, i.source_id, i.name, i.path, i.link, i.status, i.duplicate_of, "
        "a.category, a.identification_status, a.needs_review, a.description, a.model "
        "FROM images i LEFT JOIN latest_analyses a ON a.image_id = i.id "
        + (f"WHERE {' AND '.join(where)} " if where else "")
        + "ORDER BY i.id LIMIT %s OFFSET %s"
    )
    return conn.execute(sql, [*params, limit, offset]).fetchall()


def image_detail(conn, source_id: str) -> dict | None:
    img = get_image(conn, source_id)
    if not img:
        return None
    img["analysis"] = conn.execute(
        "SELECT * FROM latest_analyses WHERE image_id = %s", (img["id"],)
    ).fetchone()
    return img


def stats(conn) -> dict:
    by_source = conn.execute("SELECT source, count(*) AS n FROM images GROUP BY source").fetchall()
    by_status = conn.execute("SELECT status, count(*) AS n FROM images GROUP BY status").fetchall()
    by_cat = conn.execute("SELECT category, count(*) AS n FROM latest_analyses GROUP BY category").fetchall()
    by_id = conn.execute(
        "SELECT identification_status, count(*) AS n FROM latest_analyses GROUP BY identification_status"
    ).fetchall()
    review = conn.execute("SELECT count(*) AS n FROM latest_analyses WHERE needs_review").fetchone()["n"]
    indexed = conn.execute("SELECT count(*) AS n FROM index_state").fetchone()["n"]
    references = {r["dataset"]: r["n"] for r in
                  conn.execute("SELECT dataset, count(*) AS n FROM kb_items GROUP BY dataset").fetchall()}
    return {
        "indexed": indexed,
        "references_total": sum(references.values()),
        "references_by_dataset": references,
        "by_source": {r["source"]: r["n"] for r in by_source},
        "by_status": {r["status"]: r["n"] for r in by_status},
        "by_category": {r["category"]: r["n"] for r in by_cat},
        "by_identification": {r["identification_status"]: r["n"] for r in by_id},
        "needs_review": review,
    }
