-- Phase 1: image metadata and analysis results.
-- The original images are NOT stored: they stay at the source (public dataset,
-- Google Drive or local folder) and only the reference is kept here.

CREATE TABLE IF NOT EXISTS images (
    id               BIGSERIAL PRIMARY KEY,
    source           TEXT NOT NULL,        -- hf | drive | local | upload
    source_id        TEXT UNIQUE NOT NULL, -- e.g. hf:detection-datasets/coco/default/val/42
    name             TEXT NOT NULL,
    path             TEXT,
    link             TEXT,                 -- public page of the image
    mime_type        TEXT,
    checksum         TEXT,                 -- Drive MD5, when available
    modified         TIMESTAMPTZ,
    source_metadata  JSONB,                -- dataset labels (useful for Phase 4)
    sha256           TEXT,
    width            INT,
    height           INT,
    size_bytes       BIGINT,
    local_path       TEXT,                 -- only if KEEP_IMAGES=true
    -- new | duplicate | invalid | processed | error | review
    status           TEXT NOT NULL DEFAULT 'new',
    duplicate_of     TEXT,                 -- source_id of the original image
    error            TEXT,
    created_at       TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at       TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_images_sha256 ON images (sha256);
CREATE INDEX IF NOT EXISTS idx_images_status ON images (status);
CREATE INDEX IF NOT EXISTS idx_images_source ON images (source);

CREATE TABLE IF NOT EXISTS analyses (
    id                    BIGSERIAL PRIMARY KEY,
    image_id              BIGINT NOT NULL REFERENCES images(id) ON DELETE CASCADE,
    category              TEXT NOT NULL,
    category_source       TEXT,            -- llm | fallback
    route                 TEXT[],          -- e.g. {ocr, vision}
    ocr_text              TEXT,
    ocr_lines             JSONB,           -- [{text, confidence, bbox}]
    ocr_coverage          REAL,
    description           TEXT,
    result                JSONB NOT NULL,  -- full structured JSON
    identification_status TEXT,            -- confirmed | probable | unidentifiable
    needs_review          BOOLEAN NOT NULL DEFAULT false,
    model                 TEXT,
    duration_ms           INT,
    created_at            TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_analyses_image ON analyses (image_id);
CREATE INDEX IF NOT EXISTS idx_analyses_category ON analyses (category);
CREATE INDEX IF NOT EXISTS idx_analyses_result ON analyses USING GIN (result);

CREATE OR REPLACE VIEW latest_analyses AS
SELECT DISTINCT ON (a.image_id) a.*
FROM analyses a
ORDER BY a.image_id, a.created_at DESC;

-- Phase 2: what is already in Qdrant. The vectors live in Qdrant; this only keeps
-- what is needed to know what is missing or outdated.
CREATE TABLE IF NOT EXISTS index_state (
    image_id     BIGINT PRIMARY KEY REFERENCES images(id) ON DELETE CASCADE,
    analysis_id  BIGINT NOT NULL REFERENCES analyses(id) ON DELETE CASCADE,
    sha256       TEXT,
    model_key    TEXT NOT NULL,        -- embedding models and versions
    indexed_at   TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Phase 3: reference knowledge base. Labels and vectors live in Qdrant; these tables are
-- kept lean (hundreds of thousands of rows in a free database) for dedupe and resuming.
CREATE TABLE IF NOT EXISTS kb_items (
    source_id   TEXT PRIMARY KEY,
    sha256      BYTEA NOT NULL UNIQUE,
    dataset     TEXT NOT NULL,
    model_key   TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS kb_progress (
    dataset     TEXT PRIMARY KEY,
    pages_done  INT NOT NULL,
    updated_at  TIMESTAMPTZ NOT NULL DEFAULT now()
);
