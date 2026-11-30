# Multimodal Image Recognition

This pipeline classifies images, extracts their text with OCR and identifies what is
visible with a Vision LLM. It returns structured JSON that separates what is
**confirmed** from what is only **probable**.

- **Local model:** Qwen2.5-VL 7B through Ollama, running on your Mac. This is the model you
  will be able to fine-tune later. Gemini is only an optional fallback.
- **No personal images:** images come from public Hugging Face datasets. They are
  processed in a temporary file and deleted right after.
- **Search:** find images by text or by image, with local embeddings and Qdrant.
- **RAG identification:** retrieves similar images from a knowledge base of labeled public
  datasets, checks every claim of the model against that evidence, and abstains when it is not enough.
- **Zero cost:** the model, OCR, PostgreSQL, Qdrant and FastAPI are all free.
- **Public site without a server:** the model and the index run in the visitor's browser, on a free
  static Space. An optional free Space adds explanations by Qwen2.5-VL.
- **API:** a FastAPI app (`/analyze`, `/identify`, `/search`) and a Dockerfile, to run it yourself.

```
Source (Hugging Face · Google Drive · local folder · upload)
   │  temporary file, deleted at the end
   ▼
Validation ─► SHA-256 / deduplication ─► OCR (Apple Vision or Tesseract)
   ▼
Initial classification (Vision LLM)
   ▼
document · screenshot · diagram · component · equipment · photo · ambiguous
   ▼
Analysis with a per-category prompt ─► Evidence verification (rules in code)
   ▼
PostgreSQL: reference to the original image + JSON
   ▼
Local embeddings (SigLIP2 + E5) ─► Qdrant ─► hybrid search by text and by image

Identification (Phase 3)
query image ─► OCR + embedding ─► hybrid retrieval ─► cross-modal reranking
   ▼
Vision LLM: query image + retrieved originals (proposes names, cites references)
   ▼
Evidence check: neighbor vote + text-image match, calibrated ─► status or abstention
```

## Disk space

| Component | Approximate disk usage |
|---|---|
| Python environment | ~500 MB |
| Embedding models (downloaded on first use) | ~1 GB |
| Qwen2.5-VL 7B (4-bit) in Ollama | ~6 GB |
| Neon database (cloud, free) | 0 |
| or PostgreSQL in Docker | ~2 GB (Docker Desktop) |
| Images | 0: datasets are never downloaded in full |

If space is tight, `qwen2.5vl:3b` takes about 3 GB.

---

## Quick install (macOS)

```bash
git clone <your-repo-url>
cd <repo>
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

### 1. Local model (Ollama)

```bash
brew install ollama
ollama serve                  # or open the Ollama app
ollama pull qwen2.5vl:7b      # ~6 GB, 4-bit quantized
```

On an M3 with 18 GB, each image takes about 15 to 50 seconds. If you want a cloud fallback,
create a free key at [aistudio.google.com/apikey](https://aistudio.google.com/apikey)
and set `GEMINI_API_KEY=...` and `VISION_FALLBACK=gemini` in `.env`. Note that on the free
tier Google may use the submitted images, which is not a problem with public datasets.

### 2. Database (pick one option)

**Option A: Neon (free, no Docker, nothing on disk)**
1. Create an account at [neon.tech](https://neon.tech) and then a project.
2. Copy the connection string to `DATABASE_URL` in `.env`. It should end in `?sslmode=require`.

**Option B: local Docker**
```bash
docker compose up -d
# DATABASE_URL=postgresql://pipeline:pipeline@localhost:5432/images
# Port 5432 taken? Change POSTGRES_PORT and the port in DATABASE_URL in .env
```

The tables are created automatically on the first run.

### 3. Qdrant (Phase 2)

`docker compose up -d` also starts Qdrant, at `http://localhost:6333`. Alternatively,
create a free cluster at [cloud.qdrant.io](https://cloud.qdrant.io) and set `QDRANT_URL`
and `QDRANT_API_KEY`. With an empty `QDRANT_URL`, Phase 1 works without search.

### 4. Try it

```bash
python -m app.cli hf-check            # check that the datasets are reachable
python -m app.cli run-hf --limit 8    # 2 images of each type
python -m app.cli stats
```

And the web app:

```bash
uvicorn app.main:app --reload
# http://localhost:8000      → upload an image and see the result
# http://localhost:8000/docs → API documentation
```

---

## Image sources

### Public Hugging Face datasets (default)

```bash
python -m app.cli run-hf --limit 200                 # 'mix': 50 of each preset
python -m app.cli run-hf --preset coco --limit 50    # a single type
python -m app.cli run-hf --preset coco --offset 500  # other images from the same dataset
python -m app.cli run-hf --dataset user/dataset --split test --limit 20
```

| Preset | Image type |
|---|---|
| `coco` | Object photos |
| `cord` | Documents (receipts) |
| `ai2d` | Diagrams |
| `websight` | Web page screenshots |

See the licenses, and how to add other datasets (for example of electronic components),
in [DATASETS.md](DATASETS.md). The original labels of each dataset are kept in
`source_metadata` and will be used to measure quality in Phase 4.

### Local folder

```bash
python -m app.cli run-local ~/Desktop/test-images
```

### A single image, without a database

```bash
python -m app.cli analyze photo.jpg
```

### Google Drive (optional)

1. In the [Google Cloud Console](https://console.cloud.google.com/), create a project and enable the **Google Drive API**.
2. Configure the **OAuth consent screen** as *External* and add your email to the test users.
3. Under **Credentials**, create an **OAuth client ID** of type *Desktop app*. Save the JSON to `secrets/credentials.json`.
4. Set `DRIVE_FOLDER_ID` in `.env`. It is the code in the folder URL.

```bash
python -m app.cli auth
python -m app.cli run-drive --limit 20
```

Access is read-only (`drive.readonly`). The `secrets/` folder is in `.gitignore`.

---

## Search (Phase 2)

Each analyzed image is indexed right away (`INDEX_ON_INGEST=true`), as one Qdrant point
linked to its `source_id`. To index whatever is missing:

```bash
python -m app.cli index              # only what is missing or changed
python -m app.cli index --rebuild    # index every analysis again (references are kept)

python -m app.cli search "purchase receipt" --category document
python -m app.cli search "Cheerios" --vector ocr
python -m app.cli search-image photo.jpg --limit 5
python -m app.cli similar "hf:rafaelpadilla/coco2017/default/val/1"
```

| Vector | Content | Model |
|---|---|---|
| `visual` | the image | SigLIP2 base, 768 dimensions |
| `description` | identification, description, objects and features | multilingual-e5-small, 384 |
| `ocr` | text read from the image, if any | multilingual-e5-small, 384 |
| `lexical` | words of the description, OCR text or dataset labels | sparse BM25 |

- Text search uses all the vectors and combines their ranks with Reciprocal Rank
  Fusion. OCR only counts if it shares a word with the query.
- Filters: `category`, `identification_status`, `source`, `needs_review`, `kind`, `dataset` and `label`.
- Each result shows its rank and similarity in each vector. Search always returns the
  **closest** images, even if none of them match: similarity is not a probability and does
  not confirm an identification. Deciding when to abstain is Phase 3 work.
- The `index` command fetches the image from its source again, and rejects it if its SHA-256 changed.
- The models run on ONNX, without PyTorch, with fp16 weights. The int8 weights of SigLIP2 were
  tested and rejected (mAP 0.74 vs 0.88, over 19 queries on 60 COCO images).

---

## RAG identification (Phase 3)

```bash
python -m app.cli bulk --target 100000 --minutes 300   # grow the knowledge base (resumable)
python -m app.cli identify photo.jpg
python -m app.cli identify photo.jpg --no-llm           # evidence only, about 2 seconds
```

**The LLM never decides the status.** It proposes names and cites references. The status is
computed from two signals measured outside the LLM and combined into a calibrated probability:

- **Neighbor vote:** ground-truth labels of the most similar reference images.
- **Text match:** SigLIP2 similarity between the image and the text of the label, both absolute
  and relative to the whole vocabulary.

`confirmed` requires the precision measured on held-out images to be at least 95%, and `probable`
at least 75%. Without a calibration for the current models nothing can be confirmed. The Phase 1
rules (part numbers must appear in the OCR text, etc.) still apply, citations that were not provided
are removed, and the model may abstain. If there is no Vision LLM, the answer comes from the evidence alone.

### Knowledge base

`app/catalog.py` lists the sources. Only **training** splits are indexed, with the labels of the
dataset and no LLM involved. Model output (`kind: analysis`) is searchable but never counts as evidence.
Images are read in memory from the Parquet files of the dataset viewer, one block of rows per request:
nothing is written to disk and datasets are not downloaded in full. This needs
`pip install -r requirements-ingest.txt`.

Embedding takes about 80 ms per image on an M3, so 100,000 images take about 4 hours. Vectors are
quantized to int8 in memory, to fit the free Qdrant cluster.

### Calibration and evaluation

```bash
python -m app.evaluate calibrate                        # writes app/model_data/
python -m app.evaluate run --gates eval/gates.json      # exits with 1 if a gate fails
python -m app.evaluate llm --images 20                  # full pipeline with the Vision LLM
```

Both use validation/test splits, on different rows. Besides accuracy, the evaluation measures false
certainties: images whose class was removed from the index (`open_set_false_confirmed`) and
unrecognizable images (`degraded_false_confirmed`). Recalibrate after large changes in the knowledge base.

---

## API

| Method | Endpoint | Purpose |
|---|---|---|
| GET | `/` | Web app: upload an image and see the analysis |
| POST | `/analyze` | Analyzes an image (multipart `file`). Stores nothing and needs no database |
| GET | `/livez` | The process answers (touches no service) |
| GET | `/health` | Status of the Vision LLM, OCR, database and Qdrant |
| GET | `/datasets` | Available presets |
| POST | `/ingest` | Processes a batch in the background, e.g. `{"source":"hf","preset":"mix","limit":40}` |
| GET | `/ingest/status` | Batch progress |
| GET | `/stats` | Totals by source, status, category and identification |
| GET | `/images?source=hf&category=diagram&needs_review=true` | List with filters |
| POST | `/identify` | RAG identification (multipart `file`, optional `question`). Stores nothing |
| GET | `/search?q=...&vector=visual&category=document` | Search by text, with filters |
| POST | `/search/image` | Search by image (multipart `file`). The image is not stored |
| GET | `/images/{source_id}/similar` | Images similar to one already indexed |
| POST | `/index` | Indexes what is missing in the background (`limit`, `rebuild`) |
| GET | `/index/status` | Indexing progress |
| GET | `/images/{source_id}` | Metadata and latest analysis |
| POST | `/images/{source_id}/reprocess` | Fetches the image from its source again and re-analyzes it |

---

`POST /ingest`, `/index` and `/images/.../reprocess` need the `X-API-Key` header with the value of
`ADMIN_API_KEY`. With an empty key they only accept requests from the same computer. The analysis,
identification and search endpoints have a rate limit per IP.

---

## Result for each image

```json
{
  "image_id": "hf:rafaelpadilla/coco2017/default/val/42",
  "source": "hf",
  "link": "https://huggingface.co/datasets/rafaelpadilla/coco2017/viewer/default/val?row=42",
  "category": "object_photo",
  "route": ["vision", "visual_embeddings"],
  "ocr": { "available": true, "engine": "apple_vision", "text": "", "n_lines": 0 },
  "description": "A street with two parked cars and a bicycle leaning against a post.",
  "identification": "street scene with vehicles",
  "identification_status": "confirmed",
  "objects": [
    { "name": "car", "identification_status": "confirmed",
      "visible_features": ["four wheels", "closed body"],
      "model_or_part_number": null, "uncertainties": ["make and model"] }
  ],
  "uncertainties": ["make and model of the cars"],
  "image_quality": { "blurry": false, "incomplete": false, "notes": "" },
  "grounding_checks": [],
  "needs_review": false,
  "model": "ollama:qwen2.5vl:7b"
}
```

The model does not return made-up `confidence` values. Each identification has one of three
statuses: `confirmed` (visually confirmed), `probable` (likely identification) or
`unidentifiable` (cannot be identified).

### Anti-hallucination rules in code (`app/pipeline.py`, function `ground`)

- If the model gives a model or part number that **does not appear in the OCR text**, the object becomes `probable`.
- An `unknown` identification becomes `unidentifiable`. If the model writes a status
  (`confirmed`...) instead of a name, it counts as `unknown`.
- An overall `confirmed` without confirmed objects, or without visible features, becomes `probable`.
- Images are flagged for review (`needs_review`) if they are ambiguous, unidentifiable,
  blurry or incomplete, or if they had corrections.

---

## Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `VISION_BACKEND` | `ollama` | `ollama` (local) or `gemini` (cloud) |
| `VISION_FALLBACK` | empty | Backend to use if the primary one fails. Also gives a second opinion on ambiguous images |
| `GEMINI_MODEL` | `gemini-2.5-flash` | Free tier limits change often. If you get 429 errors, try a *flash-lite* model |
| `GEMINI_MIN_INTERVAL` | `6` | Seconds between requests. Each image makes 2 requests |
| `OCR_BACKEND` | `auto` | Apple Vision on Mac, Tesseract elsewhere (`brew install tesseract`) |
| `OCR_LANGUAGES` | `en-US` | Comma-separated. Add the languages of your documents if needed |
| `DATABASE_URL` | empty | Without a database only `/analyze` works |
| `POSTGRES_PORT` | `5432` | Local port of PostgreSQL in Docker |
| `QDRANT_URL` | empty | Empty = search disabled. `.env.example` uses the local Qdrant |
| `QDRANT_API_KEY` | empty | Only for Qdrant Cloud |
| `QDRANT_COLLECTION` | `multimodal_v2` | |
| `INDEX_ON_INGEST` | `true` | Indexes each image right after its analysis |
| `KB_TARGET` | `100000` | Number of references to reach |
| `RAG_REFERENCE_IMAGES` | `2` | Retrieved originals shown to the Vision LLM |
| `ADMIN_API_KEY` | empty | Key of the write endpoints |
| `RATE_LIMIT_PER_MINUTE` | `20` | Per IP. 0 disables it |
| `TRUST_PROXY` | `false` | `true` only behind a reverse proxy (the Dockerfile sets it) |
| `KEEP_IMAGES` | `false` | `true` keeps a local copy in `data/images/` |
| `SAVE_JSON` | `true` | Also saves each result to `data/results/` |

## Public site

Free hosting has no room for a server with these models, so the site has none:

```
GitHub Actions                               Hugging Face static Space (free, no card, never sleeps)
Qdrant ─► export ─► evaluate ─► gates ─────► page + SigLIP2 4-bit (55 MB) + index (30 MB)
                                                        │ downloaded once, then cached
                                                        ▼
                                        browser: photo ─► vector ─► 100,000 references
                                                 ─► calibrated evidence ─► status and why
```

- The photo never leaves the device. No key is published: Qdrant and Neon are only used to build.
- `app/web.py` compresses the references (PCA to 256 dimensions, int8) and evaluates **exactly the published
  files** against `eval/gates.json`. `web/core.js` is a port of `app/evidence.py`; `tests/test_web.py` and
  `scripts/check_site.mjs` check that both give the same answers.
- The model runs in WebAssembly. Do not switch to WebGPU: onnxruntime-web 1.31.1 returns wrong vectors for
  this model there (cosine 0.69), without any error.
- The 4-bit weights and the compression cost about 1 point of top-1 accuracy against the server version.
- What the site does not have: OCR, search by free text (only by name), descriptions.

```bash
python -m app.web build --out dist            # export, evaluate and assemble (reads Qdrant)
node scripts/check_site.mjs dist              # the browser code against Python, with the real model
python -m http.server -d dist/site 8080       # try it (one thread; the Space enables four)
python scripts/publish_site.py dist --dry-run # what would change in the Space
python scripts/publish_site.py dist
```

### Explain Space (optional)

`explain/` is a Gradio app for a free ZeroGPU Space. It runs `app.rag.identify` with Qwen2.5-VL 7B and
Tesseract over the same exported index: the model describes and proposes, the evidence and the OCR rules
decide the status. The site offers **Connect to Qwen** only if it was built with `--explain user/name`.
Connecting checks that the Space answers, and wakes it up if needed, without sending any image. The photo is
sent only when the visitor presses **Explain with Qwen**. GPU time is limited by Hugging Face for each visitor
(2 minutes a day without an account, 5 with a free one): an anonymous visitor got three explanations in a day.
The Space sleeps after 48 hours without visits and takes a few minutes to wake up.

### Browsers

| | Needs | Otherwise |
|---|---|---|
| Identification on the device | Chrome or Edge 91, Firefox 114, Safari 16.4 (iOS included), or newer | The page says so, and Qwen remains |
| Connect to Qwen | Chrome or Edge 86, Firefox 79, Safari 14, or newer | The page asks for an update |

The versions come from the APIs that the code uses. Tried on Linux: Chromium 101 and 112 identify, with one thread
(several never finish starting there, so the page starts again after 15 seconds), and Firefox 98 and 111 and WebKit
15.4 and 16.4 cannot identify but can use Qwen. Firefox with `resistFingerprinting` (Tor, LibreWolf) returns
random pixels: the page detects it and refuses to answer. HEIC photos only open in Safari.

`browsers.yml` runs `tests/browsers/check.mjs` on Linux (Chromium, Firefox, WebKit) and Windows (Chrome, Edge,
Firefox, WebKit) with the real model and a stub of Qwen, including browsers without the modern APIs and phone
sizes. It can also be run on a Mac, as described at the top of the file.

## Continuous deployment (GitHub Actions)

Every push to `main` is a deployment, and every deployment runs the RAG pipeline:

```
push to main ─► tests (unit + real PostgreSQL and Qdrant)
                   ├─► RAG pipeline: ingest ─► index ─► evaluate ─► quality gates
                   │        └─► site: export ─► evaluate what is published ─► browser code = Python
                   └─► Docker image: build ─► smoke test
                                          ▼  only if everything passed
                              publish to the Spaces ─► check that they answer
```

| Workflow | When | What |
|---|---|---|
| `ci.yml` | pull requests and other branches | Tests. No secrets |
| `deploy.yml` | push to `main` | The whole diagram above |
| `rag-pipeline.yml` | called by `deploy.yml`, or by hand | Ingestion, indexing, evaluation and gates |
| `ingest.yml` | every night, if the variable `NIGHTLY_INGEST` is `true` | Long ingestion, resuming where the last one stopped |
| `browsers.yml` | changes of the page in other branches, or by hand | The site in real browsers, on Linux and Windows |
| `keepalive.yml` | Mondays and Thursdays | One read, so that the free Qdrant cluster is not suspended |

The Vision LLM does not run in GitHub Actions (there is no GPU): the gates measure retrieval and evidence.
Public repositories have unlimited free minutes. In a private one the nightly job would use up the
free quota, so leave `NIGHTLY_INGEST` unset there.

### Setup

1. Create the repository. In a public one, restrict the `production` environment to the `main` branch
   (**Settings > Environments**).
2. Create a **static** Space for the site and, if you want the explanations, a **Gradio** Space with ZeroGPU.
   Add to `.env` (never to `.env.example`) `HF_SPACE`, `HF_EXPLAIN_SPACE` and `HF_WRITE_TOKEN`.
   Without them everything else runs and publishing is skipped.
3. Fill in the rest of `.env` with the cloud values (Neon, Qdrant Cloud, Hugging Face) and send them:

   ```bash
   gh auth login
   python scripts/sync_secrets.py --dry-run   # names only
   python scripts/sync_secrets.py
   ```

### Alternatives to the site without a server

The same app also runs on a server, where the backend answers the page and the API at the same address.

**A small server without a GPU**, without a Vision LLM: `/identify` answers from the evidence alone and
`/analyze` is unavailable. It does not need PostgreSQL and it only reads Qdrant. Any Ubuntu 24.04 machine with
2 CPUs and 12 GB works; `deploy/` was written for Oracle Cloud Always Free. It was never run on a real server.

1. Create the instance with `deploy/cloud-init.yml` as its cloud-init script and open TCP 80 and 443.
   Use a dedicated key: `ssh-keygen -t ed25519 -f ~/.ssh/mir_deploy -N ''`.
2. The public name can be any domain that points to the instance. Without one, use its IP with
   [sslip.io](https://sslip.io): `203-0-113-7.sslip.io`. HTTPS certificates are automatic.
3. Check the fingerprint of the host key in the console of the provider, then:

   ```bash
   HOST=203-0-113-7.sslip.io
   gh variable set SITE_HOST --body "$HOST"
   ssh-keyscan -t ed25519 "$HOST" | gh variable set VM_KNOWN_HOSTS
   gh secret set VM_SSH_KEY < ~/.ssh/mir_deploy
   ```
4. The next push to `main` publishes it. A version that does not answer is replaced by the previous one.
   Optional: a read-only Qdrant key in the secret `QDRANT_READ_KEY`, so that the server cannot write.

**Demonstrations with the Qwen of your Mac.** `scripts/share_mac.sh` starts the app and a temporary public
address (Cloudflare Quick Tunnel, no account), read-only, while the window is open.

### Dry run

Runs the real pipeline without writing anything: reads the next block of every dataset, shows what would
be ingested and indexed, and evaluates against the quality gates. PostgreSQL and the index refuse writes
(`READ_ONLY`), so it is safe while an ingestion is running somewhere else. It never publishes.

```bash
gh workflow run rag-pipeline.yml -f dry_run=true
python -m app.cli bulk --dry-run   # the same locally
```

### Where the secrets live

| Place | Used by | In the repository? |
|---|---|---|
| `.env` | your computer | Never (`.gitignore`) |
| GitHub Actions secrets | the workflows | No: encrypted, write-only, masked in the logs |

The Spaces receive no secret. The job that publishes is the only one with the write token, and it has no
database keys. They stay safe if the repository is public: pull requests from forks run only `ci.yml`, which has no
secrets. After rotating a key, change `.env` and run `sync_secrets.py` again.

```bash
git init -b main && git add . && git status   # must not show .env, secrets/ or data/
git commit -m "Multimodal RAG pipeline"
git remote add origin https://github.com/<user>/<repo>.git
git push -u origin main
```

To test the image locally:

```bash
docker build -t mir .
docker run -p 7860:7860 mir
```

## Tests

```bash
pip install pytest && pytest -q
```

The tests use a mocked model and a mocked Hugging Face, so they need no network, keys or database.
`tests/integration` uses real PostgreSQL and Qdrant containers, and is skipped unless
`TEST_DATABASE_URL` and `TEST_QDRANT_URL` are set (GitHub Actions sets them).

## Structure

```
app/
  config.py     settings (.env)
  sources.py    sources: Hugging Face, Google Drive, local folder
  drive.py      Google Drive OAuth and download
  imaging.py    validation, SHA-256, conversion (including HEIC)
  ocr.py        OCR: Apple Vision (macOS) or Tesseract
  prompts.py    system prompt and per-category instructions
  schemas.py    JSON schemas returned by the model
  vision.py     Gemini and Ollama, with fallback
  pipeline.py   orchestration, routing and evidence verification
  db.py         PostgreSQL
  embeddings.py local embeddings (SigLIP2 and E5, ONNX)
  index.py      Qdrant index and hybrid search
  lexical.py    sparse BM25 vectors
  catalog.py    datasets of the knowledge base
  bulk.py       bulk ingestion of references
  evidence.py   votes, text match, calibration, reranking
  rag.py        RAG identification
  evaluate.py   calibration, evaluation and quality gates
  security.py   admin key and rate limit
  model_data/   calibration and label vocabulary
  main.py       FastAPI API + web app
  static/       web app page
  cli.py        command line
sql/schema.sql  tables
Dockerfile      deployment
DATASETS.md     datasets and licenses
```

## Next phases

- **Fine-tuning the local model:** LoRA of Qwen2.5-VL on the Mac itself with
  [MLX](https://github.com/Blaizzy/mlx-vlm), using images and labels from public datasets.
  Only a small training set stays on disk (a few hundred MB). The Phase 1 results and the
  Phase 4 evaluation show where the base model fails and what is worth training.
- **Phase 4:** evaluation, comparing the identifications with the dataset labels (`source_metadata`).

## Troubleshooting

| Symptom | Solution |
|---|---|
| `Ollama is not running` | Run `ollama serve` or open the Ollama app |
| `Model ... is not installed` | `ollama pull qwen2.5vl:7b` |
| `GEMINI_API_KEY is missing` | Only happens with `VISION_BACKEND=gemini` or `VISION_FALLBACK=gemini` |
| Gemini 429 errors | You hit the free limit. Increase `GEMINI_MIN_INTERVAL`, wait, or change `GEMINI_MODEL` |
| `hf-check` fails for a preset | The dataset may have changed. Pick another one in DATASETS.md or use `--dataset` |
| `connection refused` on the database port | Run `docker compose up -d` or use Neon |
| Port 5432 is taken | Change `POSTGRES_PORT` and `DATABASE_URL` in `.env` (e.g. 5433) |
| `Collection ... has different vectors` | `python -m app.cli index --rebuild`, or change `QDRANT_COLLECTION` |
| Hugging Face 503/429 errors | They are retried automatically. If they persist, wait or set `HF_TOKEN` |
| OCR with `available: false` | On Linux, install `tesseract`. On Mac, check that `ocrmac` is installed |
