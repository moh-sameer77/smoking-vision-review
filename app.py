"""Loopback-only Smoking Vision API; see the README before any deployment."""
import asyncio
from contextlib import asynccontextmanager
import hmac
import logging
import os
from pathlib import Path
import re
import threading
from typing import Literal
from uuid import UUID

from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.concurrency import run_in_threadpool
from pydantic import BaseModel

from review import ReviewQueue
from vision import LocalModel, MAX_BYTES, decode_image

LOG = logging.getLogger(__name__)
STREAM_RE = re.compile(r"[a-z0-9_-]{1,24}\Z")


class Decision(BaseModel):
    state: Literal["confirmed", "dismissed"]


def create_app(detector=None, store=None, api_key=None):
    lock = threading.Lock()
    key = api_key if api_key is not None else os.getenv("VISION_API_KEY", "")

    @asynccontextmanager
    async def lifespan(app):
        if len(key) < 24:
            raise RuntimeError("Set VISION_API_KEY to a random string of at least 24 characters.")
        app.state.detector = detector or LocalModel(Path(os.getenv("VISION_MODEL_DIR", ".local/model")))
        path = Path(os.getenv("VISION_DB", ".local/review.sqlite3"))
        if store is None:
            path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        app.state.store = store or ReviewQueue(path)
        yield

    app = FastAPI(title="Smoking Vision Review API", version="0.1.0", lifespan=lifespan)

    def authorize(provided):
        if not provided or not key or not hmac.compare_digest(provided.encode(), key.encode()):
            raise HTTPException(401, "Valid X-API-Key required.")

    @app.get("/health")
    def health():
        return {"status": "ready" if hasattr(app.state, "detector") else "starting"}

    @app.post("/v1/frames")
    async def ingest(request: Request, x_frame_id: UUID = Header(),
                     x_stream: str = Header(), x_api_key: str | None = Header(default=None)):
        authorize(x_api_key)
        if not STREAM_RE.fullmatch(x_stream):
            raise HTTPException(422, "Use a short anonymous stream alias.")
        media = request.headers.get("content-type", "").split(";", 1)[0].lower()
        if media not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(415, "Use JPEG, PNG, or WebP with the matching Content-Type.")
        if not lock.acquire(blocking=False):
            raise HTTPException(429, "Inference is busy.", headers={"Retry-After": "1"})
        try:
            queue = app.state.store
            old = await run_in_threadpool(queue.cached, x_stream, str(x_frame_id))
            if old is not None:
                return old
            data = bytearray()
            try:
                async with asyncio.timeout(10):
                    async for chunk in request.stream():
                        if len(data) + len(chunk) > MAX_BYTES:
                            raise HTTPException(413, "Maximum image size is 8 MiB.")
                        data.extend(chunk)
            except TimeoutError as e:
                raise HTTPException(408, "Image upload timed out.") from e
            try:
                picture = await run_in_threadpool(decode_image, bytes(data))
            except ValueError as e:
                raise HTTPException(422, str(e)) from e
            try:
                score = await run_in_threadpool(app.state.detector.score, picture)
            except Exception as e:
                LOG.warning("image inference failed: %s", type(e).__name__)
                raise HTTPException(503, "Model inference unavailable.") from e
            return await run_in_threadpool(queue.record, x_stream, str(x_frame_id),
                                           score, app.state.detector.digest)
        finally:
            lock.release()

    @app.get("/v1/reviews")
    def reviews(limit: int = 30, x_api_key: str | None = Header(default=None)):
        authorize(x_api_key)
        if not 1 <= limit <= 100:
            raise HTTPException(422, "limit must be 1–100.")
        return {"items": app.state.store.list(limit)}

    @app.patch("/v1/reviews/{review_id}")
    def review(review_id: UUID, decision: Decision, x_api_key: str | None = Header(default=None)):
        authorize(x_api_key)
        outcome = app.state.store.decide(str(review_id), decision.state)
        if outcome == "missing":
            raise HTTPException(404, "Review not found.")
        if outcome == "already_reviewed":
            raise HTTPException(409, "Review already decided.")
        return {"id": str(review_id), "status": decision.state}

    return app


app = create_app()

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000, access_log=False, timeout_keep_alive=5)
