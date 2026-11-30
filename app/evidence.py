"""Evidence for an identification, measured outside the LLM.

Two independent signals are combined into a calibrated probability ("support"):
  vote   labels of the most similar reference images (ground truth of public datasets)
  match  SigLIP2 similarity between the query image and the text of the label, relative to
         the whole label vocabulary (`z`: standard deviations above the average label)

The weights and thresholds come from `app.evaluate calibrate`, on images that are not in the
index. Without a calibration for the current models, nothing can be `confirmed`.
"""
from __future__ import annotations

import json
import logging
import math
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

import numpy as np

from .catalog import canonical, normalize_label
from .schemas import IdStatus

log = logging.getLogger(__name__)
DATA = Path(__file__).parent / "model_data"
VOTE_NEIGHBORS = 30
VOTE_TEMPERATURE = 0.05
SCALE = 100.0  # temperature of the softmax over the vocabulary


@dataclass(frozen=True)
class Calibration:
    # Logistic weights over `Evidence.features`; `free` leaves the vote out
    with_vote: tuple[float, ...] = ()
    free: tuple[float, ...] = ()
    confirmed: float = 1.1           # thresholds on the support; 1.1 = unreachable
    probable: float = 0.5
    confirmed_free: float = 1.1
    probable_free: float = 0.5
    rerank_alpha: float = 0.0
    model_key: str = ""

    @property
    def usable(self) -> bool:
        return bool(self.with_vote and self.free)


@dataclass
class Support:
    label: str
    support: float
    status: IdStatus
    z: float
    vote: float
    in_vocabulary: bool

    def as_dict(self) -> dict:
        return {"label": self.label, "support": round(self.support, 3), "status": self.status.value,
                "text_match_z": round(self.z, 2), "neighbor_vote": round(self.vote, 3),
                "in_vocabulary": self.in_vocabulary}


@lru_cache(maxsize=1)
def load_calibration(model_key: str) -> Calibration:
    path = DATA / "calibration.json"
    if path.exists():
        c = json.loads(path.read_text())
        if c["model_key"] == model_key:
            return Calibration(**{k: tuple(v) if isinstance(v, list) else v
                                  for k, v in c.items() if k in Calibration.__dataclass_fields__})
        log.warning("calibration.json belongs to other models; run `python -m app.evaluate calibrate`")
    return Calibration()


def prompt_for(label: str) -> str:
    return f"a photo of a {label}"


class Vocabulary:
    """All the labels of the knowledge base, with their text vectors and generic names."""

    def __init__(self, labels: list[str], vectors: np.ndarray, parents: dict[str, set[str]] | None = None) -> None:
        self.labels, self.vectors, self.parents = labels, vectors.astype(np.float32), parents or {}
        self.position = {label: i for i, label in enumerate(labels)}
        self._spelling: dict[str, list[str]] = {}
        for label in labels:
            self._spelling.setdefault(canonical(label), []).append(label)
        self._children: dict[str, set[str]] = {}
        for child, names in self.parents.items():
            for name in names:
                self._children.setdefault(name, set()).add(child)

    def family(self, name: str) -> list[str]:
        """Labels that make `name` true: itself (any spelling), its kinds ("ragdoll" for "cat"),
        or, for a longer name that is not a label, the labels it starts ("audi tt rs" of 2012)."""
        out = set(self._spelling.get(canonical(name), []))
        for label in list(out):
            out |= self._children.get(label, set())
        if not out and len(name.split()) >= 2:
            out = {x for x in self.labels if x.startswith(name + " ")}
        return sorted(x for x in out if x in self.position)

    @classmethod
    def load(cls, model_key: str, path: Path = DATA / "vocabulary.npz") -> "Vocabulary | None":
        if not path.exists():
            return None
        with np.load(path, allow_pickle=False) as f:
            if str(f["model_key"]) != model_key:
                log.warning("vocabulary.npz belongs to other models; run `python -m app.evaluate calibrate`")
                return None
            return cls([str(x) for x in f["labels"]], f["vectors"],
                       {k: set(v) for k, v in json.loads(str(f["parents"])).items()})

    def save(self, model_key: str, path: Path = DATA / "vocabulary.npz") -> None:
        np.savez_compressed(path, labels=np.array(self.labels), vectors=self.vectors.astype(np.float16),
                            parents=np.array(json.dumps({k: sorted(v) for k, v in sorted(self.parents.items())})),
                            model_key=np.array(model_key))


def weights(neighbors: list[dict]) -> list[float]:
    """Weight of each of the closest references, by similarity. They add up to 1."""
    top = neighbors[:VOTE_NEIGHBORS]
    if not top:
        return []
    w = [math.exp((n["similarity"] - top[0]["similarity"]) / VOTE_TEMPERATURE) for n in top]
    return [x / sum(w) for x in w]


def vote(neighbors: list[dict]) -> dict[str, float]:
    """Similarity-weighted share of the closest references that carry each label."""
    out: dict[str, float] = {}
    for n, w in zip(neighbors, weights(neighbors)):
        for label in n.get("labels") or []:
            out[label] = out.get(label, 0.0) + w
    return out


def logistic(w: tuple[float, ...], x: list[float]) -> float:
    s = w[0] + sum(a * b for a, b in zip(w[1:], x, strict=True))
    return 1 / (1 + math.exp(-max(-30.0, min(30.0, s))))


class Evidence:
    """Evidence gathered for one image."""

    def __init__(self, visual: list[float], neighbors: list[dict], vocabulary: Vocabulary | None,
                 calibration: Calibration, embedder) -> None:
        self.visual = np.asarray(visual, dtype=np.float32)
        self.neighbors, self.vocabulary = neighbors, vocabulary
        self.calibration, self.embedder = calibration, embedder
        self.votes = vote(neighbors)
        self.top_similarity = neighbors[0]["similarity"] if neighbors else 0.0
        self._scores = vocabulary.vectors @ self.visual if vocabulary else None
        self._mean = float(self._scores.mean()) if self._scores is not None else 0.0
        self._std = float(self._scores.std()) or 1.0 if self._scores is not None else 1.0

    def cos(self, label: str) -> float:
        if self._scores is None:
            return 0.0
        pos = self.vocabulary.position.get(label)
        if pos is not None:
            return float(self._scores[pos])
        return float(np.dot(np.asarray(self.embedder.text_for_image(prompt_for(label))), self.visual))

    def z(self, label: str) -> float:
        return (self.cos(label) - self._mean) / self._std if self._scores is not None else 0.0

    def features(self, label: str) -> list[float]:
        """[z, absolute text match, top similarity, share, margin, vote].

        `z` and `vote` are relative (something is always the closest); the absolute ones tell when
        nothing is really close. `share` (softmax over the vocabulary) and `margin` (distance to the
        best other label) tell a clear winner from one among many lookalikes. The kinds of a generic
        name count for it and do not compete with it: a ragdoll is evidence for "cat"."""
        if self._scores is None:
            return [0.0, 0.0, self.top_similarity, 0.0, 0.0, self.votes.get(label, 0.0)]
        family = self.vocabulary.family(label)
        mine = [self.vocabulary.position[x] for x in family]
        own = self._scores[mine] if mine else np.array([self.cos(label)], dtype=np.float32)
        others = np.delete(self._scores, mine) if mine else self._scores
        cos, best = float(own.max()), float(others.max()) if len(others) else 0.0
        top = max(cos, best)
        a = float(np.exp(SCALE * (own - top)).sum())
        share = a / (a + float(np.exp(SCALE * (others - top)).sum()))
        names = set(family) | {label}
        votes = sum(w for n, w in zip(self.neighbors, weights(self.neighbors)) if names & set(n.get("labels") or []))
        return [(cos - self._mean) / self._std, 10 * cos, self.top_similarity, share, SCALE * (cos - best) / 10, votes]

    def support(self, name: str) -> Support:
        label, c = normalize_label(name), self.calibration
        if not label:
            return Support("", 0.0, IdStatus.unidentifiable, 0.0, 0.0, False)
        known = bool(self.vocabulary and self.vocabulary.family(label))
        x = self.features(label)
        z, v = x[0], x[-1]
        if not c.usable or self.vocabulary is None:
            p = 0.5 if v >= 0.5 else 0.0  # uncalibrated: never more than probable
            hi, lo = 1.1, 0.5
        elif known:
            p, hi, lo = logistic(c.with_vote, x), c.confirmed, c.probable
        else:
            p, hi, lo = logistic(c.free, x[:-1]), c.confirmed_free, c.probable_free
        status = IdStatus.confirmed if p >= hi else IdStatus.probable if p >= lo else IdStatus.unidentifiable
        return Support(label, p, status, z, v, known)

    def candidates(self, limit: int = 8) -> list[Support]:
        """Labels worth considering: voted by the neighbors or best matching the image, and their
        generic names (no reference is labeled just "bird": the answer when the species is not clear)."""
        labels = sorted(self.votes, key=lambda k: -self.votes[k])[:10]
        if self._scores is not None:
            labels += [self.vocabulary.labels[i] for i in np.argsort(-self._scores)[:10]]
            labels += sorted({p for x in labels for p in self.vocabulary.parents.get(x, ())})
        found = [self.support(x) for x in dict.fromkeys(labels)]
        return sorted(found, key=lambda s: -round(s.support, 4))[:limit]  # rounded: ties keep their order

    def rerank(self, hits: list[dict], limit: int = 6) -> list[dict]:
        """Cross-modal reranking: image similarity plus how well the labels of each reference
        match the query image. Near-identical label sets are limited, for diversity."""
        def score(h: dict) -> float:
            zs = [self.z(x) for x in h.get("labels") or [] if self.vocabulary and x in self.vocabulary.position]
            return h["similarity"] + self.calibration.rerank_alpha * (max(zs) if zs else 0.0)

        out, seen = [], {}
        for h in sorted(({**h, "rerank_score": round(score(h), 4)} for h in hits),
                        key=lambda h: -h["rerank_score"]):
            key = tuple(sorted(h.get("labels") or []))
            if seen.get(key, 0) < 2:
                seen[key] = seen.get(key, 0) + 1
                out.append(h)
            if len(out) == limit:
                break
        return out
