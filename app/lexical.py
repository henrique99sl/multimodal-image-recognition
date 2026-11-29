"""Sparse lexical vectors (BM25 term weights; Qdrant applies the IDF on the server)."""
from __future__ import annotations

import re
import unicodedata
import zlib
from collections import Counter

STOPWORDS = set("the and for with from that this are was not has its into over under near but all any".split())
K1, B, AVG_LEN = 1.2, 0.75, 12


def words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()
    return [w for w in re.findall(r"[a-z0-9]+", plain) if len(w) > 2 and w not in STOPWORDS]


def _index(word: str) -> int:
    return zlib.crc32(word.encode())


def document(text: str) -> tuple[list[int], list[float]]:
    ws = words(text)
    tf: dict[int, float] = Counter(_index(w) for w in ws)
    norm = K1 * (1 - B + B * len(ws) / AVG_LEN)
    return list(tf), [f * (K1 + 1) / (f + norm) for f in tf.values()]


def query(text: str) -> tuple[list[int], list[float]]:
    idx = sorted({_index(w) for w in words(text)})
    return idx, [1.0] * len(idx)
