# GLM-OCR PDF Parser on Modal

GPU-backed PDF-to-Markdown OCR service using `zai-org/GLM-OCR`, deployed as a single Modal app.

## What it does

- Accepts a PDF file upload
- Renders each page to an image
- Runs GLM-OCR page-by-page on GPU
- Returns combined Markdown output

Core implementation lives in `modal_glm_ocr.py`.

## Architecture

- `GlmOcrService` (`@app.cls`): GPU class that loads the OCR model and parses PDFs
- `api()` (`@modal.asgi_app`): FastAPI app exposing HTTP endpoints
- Shared volume: Hugging Face model cache at `/root/.cache/huggingface`

## Prerequisites

- Python 3.12+
- `uv` installed
- Modal account + CLI auth (`uv run modal token new`)

## Install dependencies

```bash
uv sync
```

## Deploy

```bash
uv run modal deploy modal_glm_ocr.py
```

After deploy, Modal prints the public URL for the ASGI function. Use that as `<MODAL_API_URL>`.

## API

### `GET /health`

Health check endpoint.

Example response:

```json
{"status":"ok"}
```

### `POST /parse`

Multipart upload endpoint for OCR.

- Content type: `multipart/form-data`
- Required field: `pdf` (must contain valid PDF bytes)

Example:

```bash
curl -X POST "<MODAL_API_URL>/parse" \
  -F "pdf=@/absolute/path/to/file.pdf"
```

Example response:

```json
{
  "markdown": "## Page 1\n\n...",
  "duration_ms": 1842
}
```

## Scaling up and down

This service has two independently scaling layers:

- HTTP layer (`api()`): receives requests and runs FastAPI
- GPU OCR layer (`GlmOcrService`): runs model inference

Current scaling behavior is controlled by these settings in `modal_glm_ocr.py`:

- `@modal.concurrent(max_inputs=20)` on `api()`:
  each API container can handle up to 20 concurrent inputs before Modal adds more API containers.
- `gpu="L40S"` on `GlmOcrService`:
  OCR runs on GPU workers; more concurrent OCR calls can trigger additional GPU containers.
- `buffer_containers=1` on `GlmOcrService`:
  keeps one extra GPU container warm to reduce cold-start latency.
- `scaledown_window=60` on both `api()` and `GlmOcrService`:
  idle containers are eligible to scale down after about 60 seconds.
- `volumes={/root/.cache/huggingface: glm-ocr-hf-cache}`:
  model files persist across container restarts/scale-to-zero, so warm-up usually avoids full re-download.
- `enable_memory_snapshot=True` and `enable_gpu_snapshot=True`:
  startup snapshots are enabled to reduce cold-start overhead.

Practical impact:

- Burst traffic: scales out API containers first, then GPU workers as OCR demand increases.
- Quiet periods: scales back in after idle windows, lowering cost.
- First request after scale-down is typically slower than steady-state requests.

## Local smoke test (Modal remote execution)

Runs the local entrypoint, but executes OCR remotely on Modal GPU:

```bash
uv run modal run modal_glm_ocr.py --document-path /absolute/path/to/file.pdf
```

## Optional: Hugging Face token (`HF_TOKEN`)

The model is fetched from Hugging Face Hub. Setting `HF_TOKEN` can reduce rate-limit and cold-start issues.

Create secret:

```bash
uv run modal secret create hf-token HF_TOKEN=your_token_here
```

To use it, attach the secret in `modal_glm_ocr.py` (for example on `@app.cls(...)` / `@app.function(...)`) and redeploy.

## Notes

- First request after deploy/scale-to-zero may be slower (model load + container warm-up).
- PDF pages are processed sequentially; large PDFs will take longer linearly with page count.
- Non-PDF uploads return HTTP `415`.
