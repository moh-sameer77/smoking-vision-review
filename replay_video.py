"""Replay an authorized local video into the loopback API at one frame per second."""
import argparse
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import time
import urllib.error
import urllib.request
import uuid

from PIL import Image

SIZE = 320


def replay(path: Path, stream: str, port: int, limit: int, key: str):
    exe = shutil.which("ffmpeg")
    if not exe:
        raise RuntimeError("Install FFmpeg to replay recorded clips.")
    if path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm", ".avi"}:
        raise ValueError("Provide a supported local video file.")
    path = path.resolve(strict=True)
    if not path.is_file():
        raise ValueError("Provide a regular local video file.")
    command = [
        exe, "-nostdin", "-hide_banner", "-loglevel", "error", "-protocol_whitelist", "file,pipe",
        "-i", str(path), "-an", "-sn", "-dn",
        "-vf", f"fps=1,scale={SIZE}:{SIZE}:force_original_aspect_ratio=decrease,"
                f"pad={SIZE}:{SIZE}:(ow-iw)/2:(oh-ih)/2",
        "-frames:v", str(limit), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:1",
    ]
    run_id = uuid.uuid4()
    endpoint = f"http://127.0.0.1:{port}/v1/frames"
    index = 0
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        assert decoder.stdout is not None
        try:
            while (frame := decoder.stdout.read(SIZE * SIZE * 3)):
                if len(frame) != SIZE * SIZE * 3:
                    raise RuntimeError("Incomplete decoded frame.")
                data = io.BytesIO()
                Image.frombytes("RGB", (SIZE, SIZE), frame).save(data, format="JPEG", quality=85)
                request = urllib.request.Request(endpoint, data=data.getvalue(), method="POST", headers={
                    "Content-Type": "image/jpeg", "X-API-Key": key, "X-Stream": stream,
                    "X-Frame-Id": str(uuid.uuid5(run_id, str(index))),
                })
                start = time.monotonic()
                try:
                    with urllib.request.urlopen(request, timeout=15) as response:
                        prediction = json.load(response)
                except urllib.error.HTTPError as exc:
                    raise RuntimeError(f"Local API returned HTTP {exc.code}.") from exc
                except urllib.error.URLError as exc:
                    raise RuntimeError("The local Smoking Vision API is unavailable.") from exc
                print(json.dumps({"second": index, **prediction}), flush=True)
                index += 1
                time.sleep(max(0, 1 - (time.monotonic() - start)))
        finally:
            if decoder.poll() is None:
                if index >= limit:
                    decoder.stdout.close()
                else:
                    decoder.terminate()
        code = decoder.wait(timeout=10)
        if code and index < limit:
            raise RuntimeError("FFmpeg could not decode the clip.")
    if not index:
        raise RuntimeError("No usable frames were decoded.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--stream", default="portfolio")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-seconds", type=int, default=15)
    a = p.parse_args()
    if not 1 <= a.max_seconds <= 60 or not 1 <= a.port <= 65535:
        p.error("duration must be 1–60 seconds and port 1–65535")
    token = os.environ.get("VISION_API_KEY", "")
    if len(token) < 24:
        p.error("set VISION_API_KEY to the same value used by the local API")
    try:
        replay(a.video, a.stream, a.port, a.max_seconds, token)
    except (OSError, ValueError, RuntimeError) as e:
        p.exit(1, f"{e}\n")
