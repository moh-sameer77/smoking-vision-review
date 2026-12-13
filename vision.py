"""Pinned, local inference for a research smoking-image classifier."""
import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import shutil
import urllib.request
import warnings

from PIL import Image, ImageOps, UnidentifiedImageError

MODEL_ID = "dima806/smoker_image_classification"
MODEL_REVISION = "67cbfeb021ded4845afef0d914f10d4f720c3772"
MODEL_HASHES = {
    "config.json": "745d3f2479ec4c5afa1f08861d2b59bf988b62dac82f6598cb192c7cb0d66213",
    "preprocessor_config.json": "a34861a24e781942424ad790b82bc99348404a2e64ea882de88c40905851698d",
    "model.safetensors": "899087cb0f715a98e3a1a240b24ead0110b6f91de8e80693ae4ac70916fb4e76",
}
MAX_BYTES = 8 * 1024 * 1024
MAX_PIXELS = 12_000_000
Image.MAX_IMAGE_PIXELS = MAX_PIXELS


def download_model(dest: Path) -> None:
    """Explicit one-time fetch. The serving process never downloads files."""
    dest.mkdir(parents=True, exist_ok=True)
    for name, expected in MODEL_HASHES.items():
        url = f"https://huggingface.co/{MODEL_ID}/resolve/{MODEL_REVISION}/{name}"
        target = dest / name
        if target.exists() and sha256(target) == expected:
            continue
        partial = dest / (name + ".partial")
        try:
            with urllib.request.urlopen(url, timeout=90) as response, partial.open("wb") as out:
                shutil.copyfileobj(response, out, length=1024 * 1024)
            if sha256(partial) != expected:
                raise RuntimeError(f"Pinned SHA-256 mismatch for {name}.")
            partial.replace(target)
        finally:
            partial.unlink(missing_ok=True)
    digest = model_digest(dest)
    (dest / "model.sha256").write_text(digest + "\n", encoding="utf-8")
    print(f"Saved {MODEL_ID}@{MODEL_REVISION} (checkpoint SHA-256: {digest})")


def sha256(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def model_digest(directory: Path) -> str:
    return sha256(directory / "model.safetensors")


def decode_image(payload: bytes) -> Image.Image:
    if not payload or len(payload) > MAX_BYTES:
        raise ValueError("Image must be between 1 byte and 8 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(io.BytesIO(payload)) as image:
                if image.format not in {"JPEG", "PNG", "WEBP"} or getattr(image, "is_animated", False):
                    raise ValueError("Only single-frame JPEG, PNG, and WebP are accepted.")
                if image.width * image.height > MAX_PIXELS:
                    raise ValueError("Image exceeds the 12-megapixel limit.")
                image.load()
                return ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, Image.DecompressionBombWarning,
            Image.DecompressionBombError) as exc:
        raise ValueError("Invalid image or image exceeds the decoding limit.") from exc


class LocalModel:
    def __init__(self, directory: Path):
        import torch
        from transformers import AutoImageProcessor, AutoModelForImageClassification

        for name, expected in MODEL_HASHES.items():
            if sha256(directory / name) != expected:
                raise ValueError(f"The local model failed verification: {name}")
        self.digest = MODEL_HASHES["model.safetensors"]
        torch.set_num_threads(max(1, min(8, os.cpu_count() or 1)))
        self.torch = torch
        self.processor = AutoImageProcessor.from_pretrained(
            str(directory), local_files_only=True, trust_remote_code=False, use_fast=False
        )
        self.model = AutoModelForImageClassification.from_pretrained(
            str(directory), local_files_only=True, use_safetensors=True, trust_remote_code=False
        ).eval()
        labels = {int(k): str(v).casefold().replace("_", "").replace(" ", "")
                  for k, v in self.model.config.id2label.items()}
        if len(labels) != 2 or set(labels.values()) != {"smoking", "notsmoking"}:
            raise ValueError(f"Unexpected checkpoint label set: {sorted(labels.values())}")
        self.index = next(k for k, v in labels.items() if v == "smoking")

    def score(self, image: Image.Image) -> float:
        inputs = self.processor(images=image, return_tensors="pt")
        with self.torch.inference_mode():
            probability_like_score = self.model(**inputs).logits.softmax(dim=-1)[0, self.index].item()
        if not math.isfinite(probability_like_score) or not 0 <= probability_like_score <= 1:
            raise RuntimeError("Model returned an invalid score.")
        return probability_like_score


def evaluate(model, manifest: Path, threshold: float) -> dict:
    counts = dict(tp=0, fp=0, tn=0, fn=0)
    with manifest.open(newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            label = row["label"]
            if label not in {"0", "1"}:
                raise ValueError("Each label must be 1 (visible smoking action) or 0.")
            path = manifest.parent / row["path"]
            with path.open("rb") as frame:
                payload = frame.read(MAX_BYTES + 1)
            predicted = model.score(decode_image(payload)) >= threshold
            counts[("t" if predicted == (label == "1") else "f") + ("p" if predicted else "n")] += 1
    def ratio(a, b):
        return a / b if b else None
    tp, fp, tn, fn = (counts[k] for k in ("tp", "fp", "tn", "fn"))
    return {"threshold": threshold, "images": sum(counts.values()), **counts,
            "precision": ratio(tp, tp + fp), "recall": ratio(tp, tp + fn),
            "false_positive_rate": ratio(fp, fp + tn)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(".local/model"))
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("download")
    predict = sub.add_parser("predict")
    predict.add_argument("image", type=Path)
    ev = sub.add_parser("evaluate")
    ev.add_argument("manifest", type=Path)
    ev.add_argument("--threshold", type=float, default=0.85)
    args = parser.parse_args()
    if args.cmd == "download":
        download_model(args.model_dir)
        return
    model = LocalModel(args.model_dir)
    if args.cmd == "evaluate":
        if not 0 < args.threshold < 1:
            parser.error("threshold must be between zero and one")
        result = evaluate(model, args.manifest, args.threshold)
    else:
        with args.image.open("rb") as f:
            result = {"smoking_score": model.score(decode_image(f.read(MAX_BYTES + 1))),
                      "checkpoint_sha256": model.digest, "score_is_calibrated": False}
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
