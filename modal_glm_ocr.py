from __future__ import annotations

import time
from tempfile import NamedTemporaryFile
from typing import Any, Iterator

import fastapi
import modal
from PIL import Image
import pypdfium2 as pdfium

MODEL_NAME = "zai-org/GLM-OCR"
APP_NAME = "glm-ocr"
MODEL_CACHE_PATH = "/root/.cache/huggingface"

app = modal.App(APP_NAME)
web_app = fastapi.FastAPI(title="GLM-OCR PDF to Markdown")

inference_image = modal.Image.debian_slim(python_version="3.12").uv_pip_install(
    "accelerate",
    "fastapi[standard]",
    "pillow",
    "pypdfium2",
    "torch",
    "torchvision",
    "transformers",
)

hf_cache_volume = modal.Volume.from_name("glm-ocr-hf-cache", create_if_missing=True)


def _iter_pdf_images(pdf_bytes: bytes, scale: float = 2.0) -> Iterator[Image.Image]:
    pdf = pdfium.PdfDocument(pdf_bytes)
    try:
        for page_idx in range(len(pdf)):
            page = pdf[page_idx]
            try:
                bitmap = page.render(scale=scale)
                yield bitmap.to_pil().convert("RGB")
            finally:
                page.close()
    finally:
        pdf.close()


@app.cls(
    image=inference_image,
    gpu="L40S",
    timeout=60 * 2,
    retries=2,
    scaledown_window=60,
    volumes={MODEL_CACHE_PATH: hf_cache_volume},
    buffer_containers=1,
    enable_memory_snapshot=True,
    experimental_options={"enable_gpu_snapshot": True},
)
class GlmOcrService:
    @modal.enter(snap=True)
    def load(self) -> None:
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.processor = AutoProcessor.from_pretrained(MODEL_NAME)
        self.model = AutoModelForImageTextToText.from_pretrained(
            pretrained_model_name_or_path=MODEL_NAME,
            torch_dtype="auto",
            device_map="auto",
        )

    @modal.method()
    def parse_document(self, document: bytes) -> str:
        page_markdown: list[str] = []
        import torch

        with torch.inference_mode():
            for index, image in enumerate(_iter_pdf_images(document), start=1):
                with NamedTemporaryFile(suffix=".png") as image_file:
                    image.save(image_file.name, format="PNG")
                    messages = [
                        {
                            "role": "user",
                            "content": [
                                {"type": "image", "url": image_file.name},
                                {"type": "text", "text": "Text Recognition:"},
                            ],
                        }
                    ]
                    inputs = self.processor.apply_chat_template(
                        messages,
                        tokenize=True,
                        add_generation_prompt=True,
                        return_dict=True,
                        return_tensors="pt",
                    ).to(self.model.device)
                    inputs.pop("token_type_ids", None)
                    generated_ids = self.model.generate(**inputs, max_new_tokens=8192)
                    output_text = self.processor.decode(
                        generated_ids[0][inputs["input_ids"].shape[1] :],
                        skip_special_tokens=True,
                    ).strip()
                    page_markdown.append(f"## Page {index}\n\n{output_text}")
                image.close()

        return "\n\n".join(page_markdown)


@web_app.post("/parse")
async def parse(pdf: fastapi.UploadFile = fastapi.File(...)) -> dict[str, Any]:
    started = time.perf_counter()
    pdf_bytes = await pdf.read()
    if not pdf_bytes.startswith(b"%PDF-"):
        raise fastapi.HTTPException(status_code=415, detail="Only PDF is supported")
    markdown = await GlmOcrService().parse_document.remote.aio(pdf_bytes)
    duration_ms = int((time.perf_counter() - started) * 1000)
    return {"markdown": markdown, "duration_ms": duration_ms}


@web_app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.function(image=inference_image, scaledown_window=60)
@modal.concurrent(max_inputs=20)
@modal.asgi_app()
def api():
    return web_app


@app.local_entrypoint()
def main(document_path: str) -> None:
    with open(document_path, "rb") as f:
        pdf_bytes = f.read()
    markdown = GlmOcrService().parse_document.remote(pdf_bytes)
    print(markdown)
