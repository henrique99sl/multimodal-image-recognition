# Deployment image (e.g. Hugging Face Spaces with the Docker SDK, Render, Fly.io).
# Uses Tesseract for OCR and, only if GEMINI_API_KEY is set, Gemini as the Vision LLM: no GPU needed.
# Without a key, /identify answers from the retrieved evidence alone.
FROM python:3.12-slim

RUN apt-get update \
 && apt-get install -y --no-install-recommends tesseract-ocr tesseract-ocr-eng \
 && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 user
USER user
ENV PATH="/home/user/.local/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    VISION_BACKEND=gemini \
    OCR_BACKEND=tesseract \
    KEEP_IMAGES=false \
    SAVE_JSON=false \
    TRUST_PROXY=true \
    HF_HUB_DISABLE_TELEMETRY=1 \
    PORT=7860
WORKDIR /home/user/app

COPY --chown=user requirements.txt .
RUN pip install --no-cache-dir --user -r requirements.txt

# Bake the embedding models in (~1 GB), so that a restart does not download them again
COPY --chown=user app/__init__.py app/embeddings.py app/imaging.py ./app/
RUN python -m app.embeddings

COPY --chown=user app ./app
COPY --chown=user sql ./sql

EXPOSE 7860
CMD ["sh", "-c", "uvicorn app.main:app --host 0.0.0.0 --port ${PORT}"]
