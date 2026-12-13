# Smoking Vision Review

A local-first computer-vision reference implementation for reviewing possible smoking activity in **authorized test images and recorded clips**. This is a new project, not a recovery of the earlier model or a copy of private reporting code.

```text
local image or FFmpeg clip
    → validated frame → pinned ViT checkpoint (CPU)
    → repeated-cue filter → metadata-only SQLite review queue
    → human confirms or dismisses
```

[![Vision CI](https://github.com/moh-sameer77/smoking-vision-review/actions/workflows/ci.yml/badge.svg)](https://github.com/moh-sameer77/smoking-vision-review/actions/workflows/ci.yml)

## Watch the 60-second walkthrough

[Open the walkthrough video](walkthrough.mp4). It shows three real CPU-model predictions from the authenticated API and a separately labeled test of the human review workflow. The photo inputs are [a 1942 Ministry of Information photograph](https://commons.wikimedia.org/wiki/File:The_work_of_the_Ministry_of_Information_during_the_Second_World_War-_Photographs_For_Publication,_UK,_1942_D8987.jpg) and [Cigarette smoking by Paolo Neo](https://commons.wikimedia.org/wiki/File:Cigarette_smoking.jpg), both listed as public domain on Wikimedia Commons. The third input is a generated solid-color control. All three examples scored in the uncertain range and opened no review; this is not an accuracy benchmark.

## Quick start

Use Python 3.12. On Linux, install the CPU build of PyTorch. On Apple Silicon, use the standard `pip install torch==2.10.0` wheel instead.

```bash
python3 -m venv .venv
. .venv/bin/activate
pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0
pip install -r requirements.txt
python -B -m unittest -v
python vision.py download
python vision.py predict authorized-test-image.jpg
```

The explicit download fetches about 343 MB once. Inference uses local files only; no credentials or images are sent to the model provider. The model, its config, and preprocessing config are checked against SHA-256 hashes. The repository contains no weights or source footage.

### Run the local API and replay a clip

```bash
export VISION_API_KEY="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python app.py
```

Use the same key in a second terminal with the virtual environment activated:

```bash
python replay_video.py ./authorized-test-clip.mp4 --max-seconds 10
curl -sS -H "X-API-Key: $VISION_API_KEY" http://127.0.0.1:8000/v1/reviews
```

Clip replay requires FFmpeg and samples at one frame per second, without saving frames to disk. Open [the local API documentation](http://127.0.0.1:8000/docs) for the image-upload and manual-review endpoints. `POST /v1/frames` accepts raw JPEG, PNG, or WebP and requires an anonymous stream alias, an idempotent frame UUID, and the API key. `PATCH /v1/reviews/{id}` accepts `{"state":"confirmed"}` or `{"state":"dismissed"}`.

### Container

The Dockerfile runs the API as a non-root user. Publish it to loopback only. If you mount the model folder read-only, make its files readable to container UID 10001. The replay utility runs on the host.

```bash
docker build -t smoking-vision-review .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e VISION_API_KEY -e VISION_MODEL_DIR=/models \
  --mount type=bind,src="$PWD/.local/model",dst=/models,readonly \
  --mount type=volume,src=smoking-vision-review,dst=/app/.local \
  smoking-vision-review
```

## What the service does

- A high-scoring frame is a **cue**, never a violation. Three consecutive candidate frames with valid spacing can open one pending review, with a 30-second cooldown per stream. Mid-range scores are marked uncertain. Old requests and review rows expire on database activity after 24 hours; row caps also bound storage.
- Frame bodies are size- and time-limited. The service holds at most one active upload/inference and returns a retry hint when busy. Requests that repeat the same frame UUID and stream return the original answer while the record is retained.
- There is no person identification, biometric database, storage of images or videos, email, live camera discovery, or automatic penalties. A reviewer must consult the separately authorized source clip rather than relying on a score alone. The queue stores only stream aliases, frame IDs, timestamps, model provenance, scores, and outcomes.

## Model and what was validated

Model: [`dima806/smoker_image_classification`](https://huggingface.co/dima806/smoker_image_classification) at revision `67cbfeb021ded4845afef0d914f10d4f720c3772` (publisher labels it Apache-2.0). It is a third-party image-level ViT classifier; the project does not train or redistribute it. Softmax scores are not calibrated probabilities and do not establish what a particular person did.

The automated suite covers access control, decoding, idempotency, timing, manual review, retention, and evaluation counts. A local run loaded the real pinned checkpoint and processed three frames from an FFmpeg-generated test pattern through the authenticated API. That checks the plumbing, **not recognition accuracy**. [GitHub Actions verified](https://github.com/moh-sameer77/smoking-vision-review/actions/runs/49103866140) a clean Docker build, all six tests as a non-root user, and a genuine model inference and retry inside the running container. The checks run automatically on new changes.

To evaluate an authorized holdout, create a CSV with columns `path,label` (path relative to the CSV; label `1` for visible smoking action, `0` otherwise), and run:

```bash
python vision.py evaluate holdout.csv --threshold 0.85
```

Before any pilot, separate training and evaluation by source/camera, use hard negatives such as pens, eating, steam, and low light, and report event-level precision, recall, false alarms per camera-hour, and latency. The provided evaluator reports **image-level** metrics only. Treat 0.85 as a demo setting, not an operating threshold. A production deployment would also require consent and retention review, access controls with individual reviewer accounts, load testing, and independent model validation.
