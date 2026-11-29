"""Public datasets that feed the reference knowledge base.

The mix is general on purpose (objects, scenes, animals, food, vehicles, art, documents...).
Only training splits are listed: validation/test splits stay out of the index, so they
can be used for calibration and evaluation without leaking the answers.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Source:
    key: str
    dataset: str
    split: str
    category: str
    label_path: tuple[str, ...] = ()       # column (and nested fields) holding the class labels
    static_labels: tuple[str, ...] = ()    # labels that hold for every image of the dataset
    cap: int = 1_000_000                   # maximum rows to read
    max_files: int = 60                    # Parquet files considered
    config: str = "default"
    weight: int = 1                        # blocks read per round
    parent: str | None = None              # generic name that is also true for every label
    # Held-out split with the same labels: (split, rows to skip)
    holdout: str | None = None


CATALOG: list[Source] = [
    Source("coco", "rafaelpadilla/coco2017", "train", "object_photo", ("objects", "label"), holdout="val",
           weight=4),
    Source("sun397", "tanganke/sun397", "train", "object_photo", ("label",), holdout="test"),
    Source("food101", "ethz/food101", "train", "object_photo", ("label",), cap=30_000, holdout="validation",
           parent="food"),
    Source("caltech101", "flwrlabs/caltech101", "train", "object_photo", ("label",)),
    Source("cars", "tanganke/stanford_cars", "train", "object_photo", ("label",), holdout="test",
           parent="car"),
    Source("aircraft", "Multimodal-Fatima/FGVC_Aircraft_train", "train", "object_photo", ("family",),
           static_labels=("airplane",), parent="airplane"),
    Source("pets", "timm/oxford-iiit-pet", "train", "object_photo", ("label",), holdout="test"),
    Source("birds", "bentrevett/caltech-ucsd-birds-200-2011", "train", "object_photo", ("label",),
           holdout="test", parent="bird"),
    Source("animals", "Rapidata/Animals-10", "train", "object_photo", ("label",), cap=15_000),
    Source("flowers", "Multimodal-Fatima/OxfordFlowers_train", "train", "object_photo", ("label",), parent="flower"),
    Source("aerial", "tanganke/resisc45", "train", "object_photo", ("label",), static_labels=("aerial view",),
           holdout="test"),
    Source("art", "huggan/wikiart", "train", "object_photo", ("genre",), static_labels=("painting",),
           cap=8_000, max_files=8),
    Source("hand_tools", "ABC-iRobotics/Hand_Tools", "train", "equipment", ("object_names",),
           static_labels=("hand tool",), config="instance_segmentation"),
    Source("cord", "naver-clova-ix/cord-v2", "validation", "document", static_labels=("receipt",)),
    Source("chartqa", "HuggingFaceM4/ChartQA", "train", "diagram", static_labels=("chart",), cap=10_000),
    Source("websight", "HuggingFaceM4/WebSight", "train", "screenshot", config="v0.2",
           static_labels=("web page screenshot",), cap=10_000, max_files=6),
]
BY_KEY = {s.key: s for s in CATALOG}

# "None"/background classes are not something an image shows
IGNORED_LABELS = {"", "none", "background", "background google"}


def normalize_label(label: str) -> str:
    label = re.sub(r"^\d+\.", "", str(label))  # "001.Black_footed_Albatross"
    return " ".join(label.replace("_", " ").replace("/", " ").lower().split())


CAT_BREEDS = {"abyssinian", "bengal", "birman", "bombay", "british shorthair", "egyptian mau", "maine coon",
              "persian", "ragdoll", "russian blue", "siamese", "sphynx"}


def parents(source: Source, label: str) -> set[str]:
    """Generic names that are true whenever `label` is (a ragdoll is a cat)."""
    if source.key == "pets":
        return {"cat" if label in CAT_BREEDS else "dog"}
    return {source.parent} - {label} if source.parent else set()


def canonical(label: str) -> str:
    """Spelling variants share it: "cup cakes", "cupcake" and "Cupcakes"."""
    words = normalize_label(label).replace("-", " ").split()
    if words and len(words[-1]) > 3 and words[-1].endswith("s") and not words[-1].endswith("ss"):
        words[-1] = words[-1][:-1]
    return "".join(words)


def _class_names(feature: Any) -> list[str] | None:
    """Find the ClassLabel names inside a (possibly nested list) feature."""
    while isinstance(feature, (dict, list)):
        if isinstance(feature, list):
            feature = feature[0] if feature else None
            continue
        if feature.get("_type") == "ClassLabel":
            return feature["names"]
        feature = feature.get("feature")
    return None


def _walk(value: Any, path: tuple[str, ...]) -> Any:
    for p in path:
        if isinstance(value, dict) and p not in value and "feature" in value:
            value = value["feature"]
        if isinstance(value, list):  # list of structs
            value = [v.get(p) for v in value if isinstance(v, dict)]
            if len(value) == 1 and isinstance(value[0], dict):
                value = value[0]
        else:
            value = value.get(p) if isinstance(value, dict) else None
    return value


def class_names(source: Source, features: list[dict]) -> list[str]:
    if not source.label_path:
        return []
    col = next((f["type"] for f in features if f["name"] == source.label_path[0]), None)
    return _class_names(_walk(col, source.label_path[1:])) or []


def labels_of(source: Source, features: list[dict], row: dict) -> list[str]:
    out = list(source.static_labels)
    if source.label_path:
        names = class_names(source, features)
        value = _walk(row.get(source.label_path[0]), source.label_path[1:])
        for v in value if isinstance(value, list) else [value]:
            if isinstance(v, int) and 0 <= v < len(names):
                out.append(names[v])
            elif isinstance(v, str):
                out.append(v)
    labels = [normalize_label(x) for x in out]
    return list(dict.fromkeys(x for x in labels if x not in IGNORED_LABELS))
