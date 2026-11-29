"""JSON schemas the Vision LLM must return.

The model is not asked for "confidence" values: they are not calibrated
probabilities. Instead it gives an identification status
(confirmed / probable / unidentifiable) and the visible evidence.
"""
from __future__ import annotations

from enum import Enum

from pydantic import BaseModel, Field


class Category(str, Enum):
    document = "document"
    screenshot = "screenshot"
    diagram = "diagram"
    electronic_component = "electronic_component"
    equipment = "equipment"
    object_photo = "object_photo"
    ambiguous = "ambiguous"


class IdStatus(str, Enum):
    confirmed = "confirmed"          # visually confirmed
    probable = "probable"            # likely identification
    unidentifiable = "unidentifiable"  # cannot be identified


class Classification(BaseModel):
    category: Category
    reason: str = Field(description="One short sentence justifying the category")


class DetectedObject(BaseModel):
    name: str = Field(description="Generic name of the object, e.g. 'resistor'")
    identification_status: IdStatus
    visible_features: list[str] = Field(description="Observable features that support the identification")
    model_or_part_number: str | None = Field(
        default=None,
        description="Only if legible in the image. Otherwise null.",
    )
    uncertainties: list[str] = Field(default_factory=list)


class ImageQuality(BaseModel):
    blurry: bool
    incomplete: bool
    notes: str = ""


class VisualAnalysis(BaseModel):
    # Order matters: the model generates the fields in this order, so the evidence
    # comes before the identification and its status.
    category: Category
    description: str = Field(description="Factual description of what is visible")
    visible_text: list[str] = Field(default_factory=list, description="Relevant legible text (labels, titles)")
    visible_features: list[str] = Field(default_factory=list)
    objects: list[DetectedObject] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    image_quality: ImageQuality
    identification: str = Field(description="Main identification, or 'unknown'")
    identification_status: IdStatus


class RagObject(BaseModel):
    name: str
    visible_features: list[str] = Field(default_factory=list)
    reference_ids: list[str] = Field(default_factory=list)
    model_or_part_number: str | None = None
    uncertainties: list[str] = Field(default_factory=list)


class RagAnswer(BaseModel):
    """What the LLM may say in Phase 3. There is no status field on purpose: see `evidence`."""

    category: Category
    description: str
    visible_text: list[str] = Field(default_factory=list)
    visible_features: list[str] = Field(default_factory=list)
    objects: list[RagObject] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    image_quality: ImageQuality
    identification: str
    abstain: bool


def strict_schema(model: type[BaseModel]) -> dict:
    """JSON Schema with every field required.

    The local model skips optional fields: without this, `objects` always came back empty.
    """
    schema = model.model_json_schema()
    for node in [schema, *schema.get("$defs", {}).values()]:
        if "properties" in node:
            node["required"] = list(node["properties"])
    return schema
