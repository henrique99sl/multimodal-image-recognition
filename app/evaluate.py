"""Calibration and evaluation of the identification evidence, on images that are not in the index.

  python -m app.evaluate calibrate            fits the weights and thresholds (writes app/model_data/)
  python -m app.evaluate run --gates FILE     measures quality; exits with 1 if a gate fails
  python -m app.evaluate llm --images 20      measures the full RAG pipeline, with the Vision LLM

Calibration and evaluation read different rows of the held-out splits. A label is only judged
inside the label space of its own dataset: COCO does not say whether a photo shows a "beach".
"""
from __future__ import annotations

import argparse
import json
import logging
import random
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from PIL import Image

from .bulk import Reader, refetch
from .catalog import CATALOG, IGNORED_LABELS, Source, canonical, class_names, normalize_label, parents
from .config import quiet_http_logs
from .embeddings import to_array
from .evidence import DATA, Calibration, Evidence, Vocabulary, load_calibration, logistic, prompt_for
from .index import ImageIndex, get_index
from .schemas import IdStatus

log = logging.getLogger(__name__)
ROWS = 10                      # rows read at each position of a held-out split
# What each status requires: precision on images of known classes, and the largest share of images
# of *unknown* classes (removed from the index) that may receive it by mistake
CONFIRMED, CONFIRMED_OPEN = 0.95, 0.05
PROBABLE, PROBABLE_OPEN = 0.75, 0.25
MIN_SELECTED = 40
NEAR_COPY = 0.985


@dataclass
class Sample:
    source: Source
    source_id: str
    sha256: str
    labels: set[str]
    array: np.ndarray
    visual: list[float]
    hits: list[dict] | None = None
    true: set[str] = field(default_factory=set)   # the labels and their generic names


def features_of(reader: Reader, s: Source) -> list[dict]:
    return reader.blocks(s)[1]


def label_spaces(reader: Reader) -> dict[str, set[str]]:
    out = {}
    for s in CATALOG:
        names = [normalize_label(n) for n in class_names(s, features_of(reader, s))] if s.label_path else []
        out[s.key] = {n for n in [*names, *map(normalize_label, s.static_labels)] if n not in IGNORED_LABELS}
        out[s.key] |= {p for n in out[s.key] for p in parents(s, n)}
    return out


def taxonomy(spaces: dict[str, set[str]]) -> dict[str, set[str]]:
    out: dict[str, set[str]] = {}
    for s in CATALOG:
        for label in spaces[s.key]:
            if (names := parents(s, label) - {label}) and label not in {"cat", "dog"}:
                out.setdefault(label, set()).update(names)
    return out


def positions(total: int, count: int, part: str) -> list[int]:
    """Positions spread over the split. Calibration takes the even blocks of ROWS rows, evaluation
    the odd ones. The grid does not depend on `count`: the two parts stay apart even when they are
    measured with different sizes."""
    blocks = total // (2 * ROWS)  # blocks available to each part
    count = min(count, blocks)
    first = 0 if part == "calibrate" else 1
    return [(2 * (i * blocks // count) + first) * ROWS for i in range(count)]


def samples(index: ImageIndex, reader: Reader, per_source: int, part: str) -> list[Sample]:
    out: list[Sample] = []
    for s in (s for s in CATALOG if s.holdout):
        try:
            total = reader.rows(s, s.holdout)
        except Exception as e:  # noqa: BLE001
            log.warning("%s: held-out split unavailable (%s)", s.key, e)
            continue
        for off in positions(total, max(1, per_source // ROWS), part):
            try:
                items = [i for i in reader.at(s, off, s.holdout, ROWS) if i.array is not None and i.labels]
            except Exception as e:  # noqa: BLE001
                log.warning("%s at row %d skipped: %s", s.key, off, e)
                continue
            if items:
                vecs = index.embedder.arrays(np.stack([i.array for i in items]))
                out += [Sample(s, i.source_id, i.sha256, set(i.labels), i.array, v,
                               true=set(i.labels).union(*(parents(s, x) for x in i.labels))) for i, v in zip(items, vecs)]
        log.info("%s: %d held-out images so far", s.key, len(out))
    with ThreadPoolExecutor(6) as pool:  # the index is remote: most of the time is latency
        for sm, hits in zip(out, pool.map(lambda sm: near(index, sm.visual), out)):
            sm.hits = hits
    return out


def near(index: ImageIndex, visual: list[float]) -> list[dict]:
    """Neighbors without near-copies of the query (some datasets repeat images across splits)."""
    return [h for h in index.neighbors(visual, 60) if h["similarity"] < NEAR_COPY][:50]


def evidence_for(index: ImageIndex, sm: Sample, vocab: Vocabulary, cal: Calibration, visual=None) -> Evidence:
    v = visual or sm.visual
    hits = near(index, v) if visual is not None or sm.hits is None else sm.hits
    return Evidence(v, hits, vocab, cal, index.embedder)


def judged(ev: Evidence, space: set[str], limit: int = 12) -> list[str]:
    """Candidate labels that this dataset can tell right from wrong."""
    voted = [x for x in sorted(ev.votes, key=lambda k: -ev.votes[k]) if x in space][:limit]
    idx = [ev.vocabulary.position[x] for x in space if x in ev.vocabulary.position]
    best = [ev.vocabulary.labels[i] for i in sorted(idx, key=lambda i: -ev._scores[i])[:limit]]
    return list(dict.fromkeys(voted + best))


def fit_logistic(x: np.ndarray, y: np.ndarray, l2: float = 1.0, steps: int = 50) -> tuple[float, ...]:
    """Logistic regression by Newton's method (no scikit-learn needed)."""
    xb = np.hstack([np.ones((len(x), 1)), x])
    w = np.zeros(xb.shape[1])
    reg = np.eye(len(w)) * l2
    reg[0, 0] = 1e-6
    for _ in range(steps):
        p = 1 / (1 + np.exp(-np.clip(xb @ w, -30, 30)))
        hess = xb.T @ (xb * (p * (1 - p))[:, None]) + reg
        step = np.linalg.solve(hess, xb.T @ (p - y) + reg @ w)
        w -= step
        if np.abs(step).max() < 1e-8:
            break
    return tuple(round(float(v), 6) for v in w)


def threshold(p: np.ndarray, y: np.ndarray, precision: float, unknown: np.ndarray, group: np.ndarray,
              max_open: float) -> float:
    """Lowest support that meets both requirements of a status (1.1 = none does)."""
    known, n_open = ~unknown, len(set(group[unknown]))
    if known.sum() < MIN_SELECTED:
        return 1.1
    order = np.argsort(-p[known])
    prec = np.cumsum(y[known][order]) / np.arange(1, known.sum() + 1)
    good = [i for i in range(MIN_SELECTED - 1, len(prec)) if prec[i] >= precision]
    if not good:
        return 1.1
    t = float(p[known][order][good[-1]])
    if n_open:  # the support of the most convincing wrong label of each unknown-class image
        worst = sorted((p[unknown & (group == g)].max() for g in set(group[unknown])), reverse=True)
        allowed = int(max_open * n_open)
        if allowed < len(worst):
            t = max(t, float(np.nextafter(worst[allowed], 2)))
    # The stricter requirement may leave too few samples to trust the result
    t = float(np.ceil(t * 1e6) / 1e6)
    return t if (p[known] >= t).sum() >= MIN_SELECTED else 1.1


def build_vocabulary(index: ImageIndex, spaces: dict[str, set[str]]) -> Vocabulary:
    labels = sorted(set().union(*spaces.values()))
    log.info("Embedding %d labels", len(labels))
    return Vocabulary(labels, np.array([index.embedder.text_for_image(prompt_for(x)) for x in labels]),
                      taxonomy(spaces))


def calibrate(index: ImageIndex, reader: Reader, per_source: int) -> dict:
    spaces = label_spaces(reader)
    vocab = build_vocabulary(index, spaces)
    data = samples(index, reader, per_source, "calibrate")
    rows, y, group, unknown = [], [], [], []
    rng = np.random.default_rng(1)
    for i, sm in enumerate(data):
        ev = evidence_for(index, sm, vocab, Calibration())
        for label in judged(ev, spaces[sm.source.key]):
            rows.append(ev.features(label))
            y.append(label in sm.true)
            group.append(i)
            unknown.append(False)
        # Open set: the true class is unknown to the index, so every other candidate is wrong.
        # Without these the model would learn that the closest class is always right.
        if sm.source.key != "coco":
            hidden = open_set(ev, sm.labels)
            for label in judged(hidden, spaces[sm.source.key] - sm.true, 4):
                rows.append(hidden.features(label))
                y.append(False)
                group.append(i)
                unknown.append(True)
        if i % 3 == 0:  # unrecognizable images: everything proposed for them is wrong
            bad = evidence_for(index, sm, vocab, Calibration(), degraded(sm, index, rng, "calibrate"))
            for label in judged(bad, set(vocab.labels), 3):
                rows.append(bad.features(label))
                y.append(False)
                group.append(i)
                unknown.append(True)
    x, y, group, unknown = np.array(rows), np.array(y, dtype=float), np.array(group), np.array(unknown)
    fit = group % 2 == 0  # weights on half of the images, thresholds on the other half
    with_vote = fit_logistic(x[fit], y[fit])
    free = fit_logistic(x[fit][:, :-1], y[fit])
    pv = np.array([logistic(with_vote, list(r)) for r in x[~fit]])
    pf = np.array([logistic(free, list(r[:-1])) for r in x[~fit]])
    pick = lambda p, prec, opn: threshold(p, y[~fit], prec, unknown[~fit], group[~fit], opn)  # noqa: E731
    alphas = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05]
    by_alpha = {a: rerank_precision(index, data, vocab, a) for a in alphas}
    best = max(alphas, key=lambda a: by_alpha[a])
    out = {
        "model_key": index.embedder.key, "with_vote": with_vote, "free": free,
        "confirmed": pick(pv, CONFIRMED, CONFIRMED_OPEN), "probable": pick(pv, PROBABLE, PROBABLE_OPEN),
        "confirmed_free": pick(pf, CONFIRMED, CONFIRMED_OPEN), "probable_free": pick(pf, PROBABLE, PROBABLE_OPEN),
        "rerank_alpha": best,
        "info": {"images": len(data), "pairs": len(y), "references": index.count(), "labels": len(vocab.labels),
                 "rerank_precision_at_6": {str(a): round(v, 4) for a, v in by_alpha.items()},
                 "date": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }
    vocab.save(index.embedder.key)
    (DATA / "calibration.json").write_text(json.dumps(out, indent=2) + "\n")
    return out


def open_set(ev: Evidence, hidden: set[str]) -> Evidence:
    """The same image as if the system had never heard of its classes.

    They must leave the vocabulary too: the score of the true label would give away that the
    others are wrong, a clue that does not exist for a class that is really unknown."""
    v = ev.vocabulary
    keep = [i for i, label in enumerate(v.labels) if label not in hidden]
    return Evidence(ev.visual.tolist(), [n for n in ev.neighbors if not hidden & set(n.get("labels") or [])],
                    Vocabulary([v.labels[i] for i in keep], v.vectors[keep], v.parents), ev.calibration, ev.embedder)


def _relevant(h: dict, labels: set[str]) -> bool:
    return bool(labels & set(h.get("labels") or []))


def rerank_precision(index: ImageIndex, data: list[Sample], vocab: Vocabulary, alpha: float) -> float:
    vals = []
    for sm in data[::2]:
        if sm.hits is None:
            sm.hits = near(index, sm.visual)
        ev = Evidence(sm.visual, sm.hits, vocab, Calibration(rerank_alpha=alpha), index.embedder)
        top = ev.rerank(sm.hits, 6)
        vals.append(np.mean([_relevant(h, sm.labels) for h in top]) if top else 0.0)
    return float(np.mean(vals)) if vals else 0.0


def degraded(sm: Sample, index: ImageIndex, rng: np.random.Generator, part: str) -> list[float]:
    """Images where nothing can be identified. Calibration and evaluation use different kinds."""
    im = Image.fromarray(((sm.array.transpose(1, 2, 0) + 1) * 127.5).astype(np.uint8))
    first = rng.random() < 0.5
    if part == "calibrate":
        if first:    # uniform noise
            im = Image.fromarray(rng.integers(0, 256, (224, 224, 3), dtype=np.uint8))
        else:        # shuffled pixels
            flat = np.asarray(im).reshape(-1, 3).copy()
            rng.shuffle(flat)
            im = Image.fromarray(flat.reshape(224, 224, 3))
    elif first:      # 3x3 thumbnail
        im = im.resize((3, 3)).resize((224, 224), Image.Resampling.BICUBIC)
    else:            # solid color with slight grain
        base = np.asarray(im).mean(axis=(0, 1)) + rng.normal(0, 6, (224, 224, 3))
        im = Image.fromarray(base.clip(0, 255).astype(np.uint8))
    return index.embedder.arrays(to_array(im)[None])[0]


def ratio(a: float, b: float) -> float | None:
    return round(a / b, 4) if b else None


def evaluate(index: ImageIndex, reader: Reader, per_source: int, data: list[Sample] | None = None) -> dict:
    cal, vocab = load_calibration(index.embedder.key), Vocabulary.load(index.embedder.key)
    if not cal.usable or vocab is None:
        raise RuntimeError("There is no calibration for the current models: run `python -m app.evaluate calibrate`")
    spaces, data = label_spaces(reader), data or samples(index, reader, per_source, "evaluate")
    if not data:
        raise RuntimeError("No held-out images could be read")
    rng = np.random.default_rng(0)
    generic = set().union(*vocab.parents.values())
    n = dict.fromkeys(("confirmed", "confirmed_ok", "probable", "probable_ok", "top1_ok", "with_confirmed",
                       "abstained", "open", "open_confirmed", "bad", "bad_confirmed"), 0)
    p10, per_dataset = [], {}
    for sm in data:
        space = spaces[sm.source.key]
        ev = evidence_for(index, sm, vocab, cal)
        found = sorted((ev.support(x) for x in judged(ev, space)), key=lambda s: -s.support)
        specific = [s for s in found if sm.source.key == "coco" or s.label not in generic]
        top_ok = bool(specific) and specific[0].label in sm.labels
        n["top1_ok"] += top_ok
        d = per_dataset.setdefault(sm.source.key, {"images": 0, "top1_ok": 0})
        d["images"] += 1
        d["top1_ok"] += top_ok
        n["with_confirmed"] += any(s.status == IdStatus.confirmed for s in found)
        n["abstained"] += all(s.status == IdStatus.unidentifiable for s in found)
        for s in found:
            if s.status != IdStatus.unidentifiable:
                n[s.status.value] += 1
                n[f"{s.status.value}_ok"] += s.label in sm.true
        p10.append(np.mean([_relevant(h, sm.labels) for h in ev.neighbors[:10]]) if ev.neighbors else 0.0)
        if sm.source.key != "coco":  # single-label datasets: any other class is wrong
            hidden = open_set(ev, sm.labels)
            n["open"] += 1
            n["open_confirmed"] += any(hidden.support(x).status == IdStatus.confirmed
                                       for x in judged(hidden, space - sm.true))
        if rng.random() < 0.3:
            bad = evidence_for(index, sm, vocab, cal, degraded(sm, index, rng, "evaluate"))
            n["bad"] += 1
            n["bad_confirmed"] += any(s.status == IdStatus.confirmed for s in bad.candidates())
    total = len(data)
    return {
        "images": total, "references": index.count(),
        "retrieval_precision_at_10": round(float(np.mean(p10)), 4),
        "top1_accuracy": ratio(n["top1_ok"], total),
        "confirmed_precision": ratio(n["confirmed_ok"], n["confirmed"]),
        "probable_precision": ratio(n["probable_ok"], n["probable"]),
        "images_with_confirmed": ratio(n["with_confirmed"], total),
        "abstention_rate": ratio(n["abstained"], total),
        "open_set_false_confirmed": ratio(n["open_confirmed"], n["open"]),
        "degraded_false_confirmed": ratio(n["bad_confirmed"], n["bad"]),
        "top1_by_dataset": {k: ratio(v["top1_ok"], v["images"]) for k, v in per_dataset.items()},
    }


def check_gates(metrics: dict, gates: dict) -> list[str]:
    """A missing metric fails its gate: not having measured is not the same as passing."""
    failed = []
    for name, rule in gates.items():
        v = metrics.get(name)
        if v is None or ("min" in rule and v < rule["min"]) or ("max" in rule and v > rule["max"]):
            failed.append(f"{name} = {v}, required {rule}")
    return failed


def evaluate_llm(index: ImageIndex, reader: Reader, images: int, seed: int = 0) -> dict:
    """Full pipeline. Objects named by the LLM are judged when their name is a label of the dataset."""
    from . import rag
    from .vision import VisionRouter

    router, spaces = VisionRouter(), label_spaces(reader)
    data = samples(index, reader, 60, "evaluate")
    random.Random(seed).shuffle(data)
    count: dict[str, list[int]] = {}
    details = []
    for sm in data[:images]:
        try:
            raw = refetch(sm.source_id)
        except Exception as e:  # noqa: BLE001
            log.warning("%s skipped: %s", sm.source_id, e)
            continue
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "q.img"
            path.write_bytes(raw)
            res = rag.identify(index, path, router)
        for o in res["objects"]:
            name = normalize_label(o["name"])
            if name in spaces[sm.source.key]:
                c = count.setdefault(o["identification_status"], [0, 0])
                c[0] += 1
                c[1] += name in sm.true
        name = f" {normalize_label(res['identification'])} "
        right = any(f" {x} " in name or canonical(x) == canonical(name) for x in sm.true)
        details.append({"correct": right, "source_id": sm.source_id, "labels": sorted(sm.labels), "mode": res["mode"],
                        "identification": res["identification"], "status": res["identification_status"],
                        "objects": [(o["name"], o["identification_status"]) for o in res["objects"]],
                        "ms": res["duration_ms"]})
        log.info("%s", details[-1])
    main: dict[str, list[int]] = {}
    for d in details:
        c = main.setdefault(d["status"], [0, 0])
        c[0] += 1
        c[1] += d["correct"]
    st = [d["status"] for d in details]
    return {"images": len(details), "status": {s: st.count(s) for s in sorted(set(st))},
            "main_identification": {k: {"images": a, "names_a_true_label": b} for k, (a, b) in main.items()},
            "objects_precision": {k: {"judged": a, "precision": ratio(b, a)} for k, (a, b) in count.items()},
            "details": details}


def markdown(metrics: dict, failed: list[str]) -> str:
    lines = ["## RAG evaluation", "", "| Metric | Value |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in metrics.items()]
    lines += ["", "**Gates passed**" if not failed else "**Gates failed:**", *(f"- {f}" for f in failed)]
    return "\n".join(lines) + "\n"


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    quiet_http_logs()
    p = argparse.ArgumentParser(prog="python -m app.evaluate")
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("calibrate")
    c.add_argument("--per-source", type=int, default=300)
    r = sub.add_parser("run")
    r.add_argument("--per-source", type=int, default=100)
    r.add_argument("--gates", type=Path)
    r.add_argument("--out", type=Path)
    r.add_argument("--summary", type=Path)
    m = sub.add_parser("llm")
    m.add_argument("--images", type=int, default=20)
    a = p.parse_args()
    index, reader = get_index(), Reader()
    if a.cmd == "calibrate":
        print(json.dumps(calibrate(index, reader, a.per_source), indent=2))
    elif a.cmd == "llm":
        print(json.dumps(evaluate_llm(index, reader, a.images), indent=2))
    else:
        metrics = evaluate(index, reader, a.per_source)
        failed = check_gates(metrics, json.loads(a.gates.read_text())) if a.gates else []
        print(json.dumps(metrics, indent=2))
        if a.out:
            a.out.write_text(json.dumps({**metrics, "failed_gates": failed}, indent=2) + "\n")
        if a.summary:
            with a.summary.open("a") as f:
                f.write(markdown(metrics, failed))
        if failed:
            print("\n".join(["Quality gates failed:", *failed]), file=sys.stderr)
            sys.exit(1)


if __name__ == "__main__":
    main()
