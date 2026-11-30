"""Local embeddings with ONNX Runtime (no PyTorch).

- Images, and text used to find images: SigLIP2 base (768 dimensions).
- Text used to find text: multilingual-e5-small (384 dimensions).

We use the fp16 weights. The int8 SigLIP2 image weights are smaller but lose a
lot of search quality. Revisions are pinned: vectors from different models are not
comparable. Each model is loaded only when needed.
"""
from __future__ import annotations

import threading
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .imaging import to_rgb

VISUAL_REPO = "onnx-community/siglip2-base-patch16-224-ONNX"
VISUAL_REV = "ba1f3b0843f24bc5417d38e19c37b287d719b2f4"
TEXT_REPO = "Xenova/multilingual-e5-small"
TEXT_REV = "761b726dd34fb83930e26aab4e9ac3899aa1fa78"
VISUAL_DIM, TEXT_DIM = 768, 384

# Change it whenever the vectors or what is stored with them change: it forces a reindex
MODEL_KEY = f"siglip2-b16-224-fp16@{VISUAL_REV[:8]}+e5-small-fp16@{TEXT_REV[:8]}+v2"


def _unit(v: np.ndarray) -> list[float]:
    v = np.asarray(v, dtype=np.float32).reshape(-1)
    norm = float(np.linalg.norm(v))
    if not np.isfinite(norm) or norm == 0:
        raise ValueError("the model returned an invalid vector")
    return (v / norm).tolist()


def preprocess(path: Path) -> np.ndarray:
    """224x224 RGB in [-1, 1], as SigLIP2 expects."""
    with Image.open(path) as im:
        return to_array(ImageOps.exif_transpose(im))[None]


def to_array(im: Image.Image) -> np.ndarray:
    im = to_rgb(im).resize((224, 224), Image.Resampling.BILINEAR)
    return (np.asarray(im, dtype=np.float32) / 127.5 - 1.0).transpose(2, 0, 1)


class Embedder:
    key = MODEL_KEY
    vision_file = "onnx/vision_model_fp16.onnx"

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cache: dict[tuple, object] = {}

    def _load(self, kind: str, repo: str, rev: str, file: str):
        with self._lock:
            if (repo, file) not in self._cache:
                from huggingface_hub import hf_hub_download

                path = hf_hub_download(repo, file, revision=rev)
                if kind == "tokenizer":
                    from tokenizers import Tokenizer

                    tok = Tokenizer.from_file(path)
                    if repo == VISUAL_REPO:  # SigLIP was trained with a fixed 64 tokens
                        tok.enable_truncation(64)
                        tok.enable_padding(length=64, pad_id=0, pad_token="<pad>")
                    else:
                        tok.enable_truncation(512)
                        tok.no_padding()
                    self._cache[repo, file] = tok
                else:
                    import onnxruntime as ort

                    self._cache[repo, file] = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
            return self._cache[repo, file]

    def image(self, path: Path) -> list[float]:
        s = self._load("onnx", VISUAL_REPO, VISUAL_REV, self.vision_file)
        return _unit(s.run(["pooler_output"], {"pixel_values": preprocess(path)})[0])

    def arrays(self, x: np.ndarray, batch: int = 8) -> list[list[float]]:
        """Vectors for already preprocessed images (see `to_array`)."""
        s = self._load("onnx", VISUAL_REPO, VISUAL_REV, self.vision_file)
        return [_unit(v) for i in range(0, len(x), batch)
                for v in s.run(["pooler_output"], {"pixel_values": x[i:i + batch]})[0]]

    def text_for_image(self, text: str) -> list[float]:
        """Text vector in the image space (text -> image)."""
        tok = self._load("tokenizer", VISUAL_REPO, VISUAL_REV, "tokenizer.json")
        s = self._load("onnx", VISUAL_REPO, VISUAL_REV, "onnx/text_model_fp16.onnx")
        ids = np.array([tok.encode(text.lower()).ids], dtype=np.int64)
        return _unit(s.run(["pooler_output"], {"input_ids": ids})[0])

    def passage(self, text: str) -> list[float]:
        return self._e5("passage: " + text)

    def query(self, text: str) -> list[float]:
        return self._e5("query: " + text)

    def _e5(self, text: str) -> list[float]:
        tok = self._load("tokenizer", TEXT_REPO, TEXT_REV, "tokenizer.json")
        s = self._load("onnx", TEXT_REPO, TEXT_REV, "onnx/model_fp16.onnx")
        ids = np.array([tok.encode(text).ids], dtype=np.int64)
        out = s.run(None, {"input_ids": ids, "attention_mask": np.ones_like(ids),
                           "token_type_ids": np.zeros_like(ids)})[0]
        return _unit(out[0].mean(axis=0))


def download() -> None:
    """Fetch every model file (used to bake them into the Docker image and warm the CI cache)."""
    from huggingface_hub import hf_hub_download

    for repo, rev, files in (
        (VISUAL_REPO, VISUAL_REV, ("onnx/vision_model_fp16.onnx", "onnx/text_model_fp16.onnx", "tokenizer.json")),
        (TEXT_REPO, TEXT_REV, ("onnx/model_fp16.onnx", "tokenizer.json")),
    ):
        for f in files:
            hf_hub_download(repo, f, revision=rev)


if __name__ == "__main__":
    download()
