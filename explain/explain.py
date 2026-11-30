"""Optional Space of the public site: Qwen2.5-VL describes an image and reads its text.

It runs on ZeroGPU (free). Everything except the model is the code of the app: the same evidence,
OCR and rules decide the status, so the model can describe but cannot confirm anything by itself.
The image is only kept in a temporary file while the request runs, and nothing is logged about it.
"""
import os

os.environ.update(VISION_BACKEND="none", VISION_FALLBACK="", OCR_BACKEND="tesseract", VISION_MAX_SIDE="1024",
                  DATABASE_URL="", QDRANT_URL="", SAVE_JSON="false", GRADIO_ANALYTICS_ENABLED="False",
                  HF_HUB_DISABLE_TELEMETRY="1")

import spaces  # isort: skip  (it must come before torch)
import base64
import io
import logging
from pathlib import Path

import gradio as gr
import pytesseract
import torch
from PIL import Image
from transformers import AutoModelForImageTextToText, AutoProcessor

from app.config import quiet_http_logs
from app.imaging import InvalidImage
from app.prompts import SYSTEM
from app.rag import identify_bytes
from app.vision import json_instructions, parse_json
from app.web import WebIndex

logging.basicConfig(level=logging.WARNING)
quiet_http_logs()
log = logging.getLogger("explain")
MODEL = os.environ.get("EXPLAIN_MODEL", "Qwen/Qwen2.5-VL-7B-Instruct")
REVISION = os.environ.get("EXPLAIN_REVISION", "cc594898137f460bfe9f0759e9844b3ce807cfb5")
DEVICE = os.environ.get("EXPLAIN_DEVICE", "cuda")
# A call is refused if the visitor has less than GPU_SECONDS left, even if it would use less
MAX_IMAGE_MB, MAX_QUESTION, MAX_TOKENS, GPU_SECONDS = 4, 300, 800, 30

if "eng" not in pytesseract.get_languages():  # part numbers are checked against the OCR text: never start without it
    raise RuntimeError("Tesseract is not installed")
processor = AutoProcessor.from_pretrained(MODEL, revision=REVISION)
model = AutoModelForImageTextToText.from_pretrained(MODEL, revision=REVISION, dtype=torch.bfloat16).to(DEVICE).eval()
index = WebIndex(Path(__file__).parent / "data")


@spaces.GPU(duration=GPU_SECONDS)
def generate(system: str, prompt: str, images: list[bytes]) -> str:
    content = [{"type": "image", "image": Image.open(io.BytesIO(i)).convert("RGB")} for i in images]
    messages = [{"role": "system", "content": [{"type": "text", "text": system}]},
                {"role": "user", "content": [*content, {"type": "text", "text": prompt}]}]
    inputs = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=True, return_dict=True,
                                           return_tensors="pt").to(model.device)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=MAX_TOKENS, do_sample=False)
    return processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]


class Router:
    def ask(self, prompt, images, schema):
        return parse_json(generate(SYSTEM, prompt + json_instructions(schema), images), schema), MODEL


def explain(image: str, question: str) -> dict:
    """`image`: data URI of a JPEG, PNG or WebP."""
    head, _, body = (image or "").partition(",")
    if not head.startswith("data:image/") or not head.endswith(";base64"):
        return {"error": "Send the image as a base64 data URI"}
    if len(body) > MAX_IMAGE_MB * 1_400_000:
        return {"error": f"The image is larger than {MAX_IMAGE_MB} MB"}
    try:
        return identify_bytes(index, base64.b64decode(body, validate=True), Router(), (question or "")[:MAX_QUESTION])
    except (InvalidImage, ValueError) as e:
        return {"error": f"That image cannot be used: {e}" if isinstance(e, InvalidImage) else "That is not a valid image"}
    except Exception as e:  # noqa: BLE001 - the text of an internal error is never shown to visitors
        log.warning("explain failed: %s", type(e).__name__)
        quota = any(w in str(e).lower() for w in ("quota", "gpu limit", "zerogpu"))
        return {"error": "Your free GPU time for today is used up. Try again tomorrow." if quota
                else "The model could not answer. Try again in a minute."}


with gr.Blocks(title="Explain an image", analytics_enabled=False) as demo:
    gr.Markdown("### Explain an image\nThis is the language model behind the **Explain** button of the image "
                "recognition site. Photos are processed in memory and deleted at the end of each request.")
    image = gr.Textbox(label="Image (data URI)", max_lines=1)
    question = gr.Textbox(label="What to pay attention to", max_lines=2)
    out = gr.JSON(label="Answer")
    gr.Button("Explain").click(explain, [image, question], out, api_name="explain", concurrency_limit=2)

if __name__ == "__main__":
    demo.queue(max_size=20).launch(show_error=False)
