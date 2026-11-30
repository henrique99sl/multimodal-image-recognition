"""Vision LLM clients: Gemini (cloud, free tier) and local Qwen2.5-VL (Ollama)."""
from __future__ import annotations

import base64
import json
import logging
import threading
import time
from typing import TypeVar

import httpx
from pydantic import BaseModel, ValidationError

from .config import settings
from .prompts import SYSTEM
from .schemas import strict_schema

log = logging.getLogger(__name__)
T = TypeVar("T", bound=BaseModel)


class VisionError(Exception):
    pass


def _images(image: bytes | list[bytes]) -> list[bytes]:
    return image if isinstance(image, list) else [image]


def json_instructions(schema: type[BaseModel]) -> str:
    """For runtimes that cannot force the output to follow a schema: describe it in the prompt."""
    return ("\n\nReturn a single JSON object and nothing else. It must follow this JSON Schema, with every "
            f"field present:\n{json.dumps(strict_schema(schema), separators=(',', ':'))}")


def parse_json(text: str, schema: type[T]) -> T:
    """The object inside the answer of the model. What does not follow the schema is an error, never a guess."""
    start, end = text.find("{"), text.rfind("}")
    try:
        return schema.model_validate_json(text[start:end + 1] if 0 <= start < end else "")
    except ValidationError as e:
        raise VisionError(f"The model did not return a valid answer ({e.error_count()} problems)") from e


class OllamaVision:
    def __init__(self) -> None:
        self.model = settings.ollama_model
        self.client = httpx.Client(base_url=settings.ollama_url, timeout=settings.ollama_timeout)
        self.label = f"ollama:{self.model}"

    def check(self) -> None:
        try:
            tags = self.client.get("/api/tags").json()
        except httpx.HTTPError as e:
            raise VisionError(f"Ollama is not running at {settings.ollama_url}: {e}") from e
        names = {m["name"] for m in tags.get("models", [])}
        if self.model not in names and f"{self.model}:latest" not in names:
            raise VisionError(f"Model {self.model} is not installed. Run: ollama pull {self.model}")

    def ask(self, system: str, prompt: str, image: bytes | list[bytes], schema: type[T]) -> T:
        payload = {
            "model": self.model,
            "stream": False,
            "keep_alive": "15m",
            "format": strict_schema(schema),
            "options": {"temperature": 0, "num_ctx": 8192, "num_predict": 2048},
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": prompt, "images": [base64.b64encode(i).decode() for i in _images(image)]},
            ],
        }
        try:
            r = self.client.post("/api/chat", json=payload)
            r.raise_for_status()
            return schema.model_validate_json(r.json()["message"]["content"])
        except (httpx.HTTPError, KeyError, ValidationError, json.JSONDecodeError) as e:
            raise VisionError(f"Ollama failed: {e}") from e


class GeminiVision:
    """Gemini API. On the free tier Google may use the submitted data: use public images only."""

    def __init__(self) -> None:
        if not settings.gemini_api_key:
            raise VisionError("GEMINI_API_KEY is missing from .env (create one at https://aistudio.google.com/apikey)")
        from google import genai

        self.client = genai.Client(api_key=settings.gemini_api_key)
        self.model = settings.gemini_model
        self.label = f"gemini:{self.model}"
        self._lock = threading.Lock()
        self._last = 0.0

    def check(self) -> None:
        pass  # the key is validated on the first request

    def _throttle(self) -> None:
        with self._lock:
            wait = settings.gemini_min_interval - (time.monotonic() - self._last)
            if wait > 0:
                time.sleep(wait)
            self._last = time.monotonic()

    def ask(self, system: str, prompt: str, image: bytes | list[bytes], schema: type[T]) -> T:
        from google.genai import errors, types

        config = types.GenerateContentConfig(
            system_instruction=system,
            temperature=0,
            response_mime_type="application/json",
            response_schema=schema,
        )
        contents = [*(types.Part.from_bytes(data=i, mime_type="image/jpeg") for i in _images(image)), prompt]
        last_err: Exception | None = None
        for attempt in range(4):
            self._throttle()
            try:
                resp = self.client.models.generate_content(model=self.model, contents=contents, config=config)
                return schema.model_validate_json(resp.text or "")
            except errors.APIError as e:
                last_err = e
                if getattr(e, "code", None) in (429, 500, 503) and attempt < 3:
                    delay = 15 * (attempt + 1)
                    log.warning("Gemini %s; retrying in %ss", e.code, delay)
                    time.sleep(delay)
                    continue
                break
            except (ValidationError, json.JSONDecodeError) as e:
                last_err = e
                break
        raise VisionError(f"Gemini failed: {last_err}")


BACKENDS = {"gemini": GeminiVision, "ollama": OllamaVision}


def make_backend(name: str):
    if name not in BACKENDS:
        raise VisionError(f"Unknown VISION_BACKEND: {name!r} (use gemini, ollama or none)")
    b = BACKENDS[name]()
    b.check()
    return b


class VisionRouter:
    """Primary backend + optional fallback."""

    def __init__(self) -> None:
        if settings.vision_backend == "none":  # a server without a GPU: no model is ever called
            raise VisionError("No Vision LLM on this server")
        self.primary = make_backend(settings.vision_backend)
        fb = settings.vision_fallback.strip()
        self.fallback = None
        if fb and fb != settings.vision_backend:
            try:
                self.fallback = make_backend(fb)
            except VisionError as e:
                log.warning("Fallback %s unavailable: %s", fb, e)

    def ask(self, prompt: str, jpeg: bytes | list[bytes], schema):
        try:
            return self.primary.ask(SYSTEM, prompt, jpeg, schema), self.primary.label
        except VisionError as e:
            if not self.fallback:
                raise
            log.warning("%s — trying %s", e, self.fallback.label)
            return self.fallback.ask(SYSTEM, prompt, jpeg, schema), self.fallback.label

    def second_opinion(self, prompt: str, jpeg: bytes | list[bytes], schema):
        """For ambiguous images: ask the fallback for a second opinion, if there is one."""
        if not self.fallback:
            return None
        try:
            return self.fallback.ask(SYSTEM, prompt, jpeg, schema), self.fallback.label
        except VisionError as e:
            log.warning("%s", e)
            return None
