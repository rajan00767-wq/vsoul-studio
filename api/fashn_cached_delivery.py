"""Opt-in review candidate for a hash-matched, admitted FASHN cache entry."""

import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

import numpy as np
from PIL import Image

from scripts.v13_3_26_delivery import composite, framing_plan, render_passport, validate_background


def _digest(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _background(value):
    if re.fullmatch(r"\s*\d{1,3}(\s*,\s*\d{1,3}){2}\s*", value):
        rgb = [int(x) for x in value.split(",")]
        if max(rgb) > 255:
            raise ValueError("Invalid RGB background")
        return "#" + "".join(f"{value:02x}" for value in rgb)
    return value


def review_cached_fashn(person, garment, background, job_id, *, cache, destination):
    if os.getenv("VSOUL_ENABLE_FASHN_CACHED_REVIEW") != "1":
        raise RuntimeError("The isolated FASHN cached review engine is disabled")
    if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", job_id):
        raise ValueError("Invalid job ID")
    inventory = json.loads((cache / "verified_outputs.json").read_bytes())
    source_hash, garment_hash = _digest(person), _digest(garment)
    matches = [(key, files["files"]) for key, files in inventory.items()
               if files["files"]["original.png"]["sha256"] == source_hash
               and files["files"]["uniform_reference.png"]["sha256"] == garment_hash]
    if len(matches) != 1:
        raise ValueError("No unique admitted cached FASHN result for these inputs")
    case, files = matches[0]
    if not re.fullmatch(r"pilot-[0-9a-f]{16}", case):
        raise ValueError("Invalid cache case")
    root = cache / case
    import_manifest = json.loads((root / "generation_metrics.json").read_bytes())
    if import_manifest["raw"]["sha256"] != files["raw.png"]["sha256"]:
        raise ValueError("FASHN generation receipt does not match the cache")
    events = json.loads((cache / "wfp_fashn_events.json").read_bytes())
    if not any(event["event_id"] == 5157 and event["process_id"] == import_manifest["pid"]
               and event["application"].lower().endswith("\\vsoul_v1325_python.exe") for event in events):
        raise ValueError("Cached generation lacks a matching local isolation receipt")
    for name in ("raw.png", "foreground_alpha.png"):
        if _digest(root / name) != files[name]["sha256"]:
            raise ValueError(f"Cached {name} changed")
    with Image.open(root / "raw.png") as raw, Image.open(root / "foreground_alpha.png") as matte:
        rgb, alpha = np.asarray(raw.convert("RGB")), np.asarray(matte)
    background = _background(background)
    output = composite(rgb, alpha, background)
    if not validate_background(output, alpha, background):
        raise ValueError("Cached composite failed background validation")
    metrics = json.loads((root / "matte_metrics.json").read_bytes())
    crop = metrics["crop"]["crop_box"]
    height, width = alpha.shape
    eyes = np.asarray(metrics["geometry"]["eye_center_fraction"]) * [width, height]
    with Image.open(person) as original:
        resolution_scale = min(original.width / width, original.height / height)
    plan = framing_plan(alpha, eyes, (crop[3] - crop[1]) / 2, resolution_scale)
    if plan["status"] == "framing_pass":
        output = render_passport(output, plan["crop_box"], background)
    destination.mkdir(parents=True, exist_ok=True)
    target = destination / f"{job_id}_fashn_review.png"
    with NamedTemporaryFile(dir=destination, suffix=".png", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            output.save(stream, format="PNG", dpi=(300, 300))
        except BaseException:
            stream.close()
            temporary.unlink(missing_ok=True)
            raise
    try:
        temporary.replace(target)
    finally:
        temporary.unlink(missing_ok=True)
    return target, plan
