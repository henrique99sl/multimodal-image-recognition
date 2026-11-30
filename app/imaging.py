"""Image validation, hashing and preparation."""
from __future__ import annotations

import base64
import hashlib
import io
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageOps

try:  # HEIC/HEIF support (iPhone photos)
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:  # pragma: no cover
    pass

Image.MAX_IMAGE_PIXELS = 120_000_000


@dataclass
class ImageInfo:
    sha256: str
    width: int
    height: int
    size_bytes: int


class InvalidImage(Exception):
    pass


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def validate(path: Path, min_side: int, max_mb: int) -> ImageInfo:
    size = path.stat().st_size
    if size == 0:
        raise InvalidImage("empty file")
    if size > max_mb * 1024 * 1024:
        raise InvalidImage(f"file larger than {max_mb} MB")
    try:
        with Image.open(path) as im:
            im.verify()  # detects corrupted files
        with Image.open(path) as im:
            im = ImageOps.exif_transpose(im)
            w, h = im.size
    except Exception as e:  # noqa: BLE001
        raise InvalidImage("not a valid image") from e  # the original text may show a server path
    if min(w, h) < min_side:
        raise InvalidImage(f"image too small ({w}x{h})")
    return ImageInfo(sha256=sha256_file(path), width=w, height=h, size_bytes=size)


def to_rgb(im: Image.Image) -> Image.Image:
    """Convert to RGB; transparent areas become white."""
    if im.mode not in ("RGB", "L"):
        im = im.convert("RGBA")
        bg = Image.new("RGB", im.size, (255, 255, 255))
        bg.paste(im, mask=im.split()[-1])
        im = bg
    return im.convert("RGB")


def to_jpeg(path: Path, max_side: int) -> bytes:
    """Convert to RGB JPEG, fix the EXIF rotation and reduce the size."""
    with Image.open(path) as im:
        im = to_rgb(ImageOps.exif_transpose(im))
        im.thumbnail((max_side, max_side))
        out = io.BytesIO()
        im.save(out, format="JPEG", quality=90)
        return out.getvalue()


def to_base64_jpeg(path: Path, max_side: int) -> str:
    return base64.b64encode(to_jpeg(path, max_side)).decode()
