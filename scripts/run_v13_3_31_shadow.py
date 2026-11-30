"""Compare two deterministic shadow lifts on the approved V13.3.30 input."""

import hashlib
import json
from pathlib import Path
from statistics import median
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from school_id_shadow import lift_face_shadow
from v13_3_25_batch import face_provider


def run():
    root = Path("outputs/production_acceptance")
    prior, dest = root / "v13_3_30", root / "v13_3_31"
    dest.mkdir(exist_ok=True)
    path = prior / "authorized_sunlight.png"
    intake = json.loads((prior / "sunlight_intake.json").read_bytes())
    assert intake["file_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    rgb = np.array(Image.open(path).convert("RGB"))
    faces = face_provider()
    source = faces.inspect(rgb[..., ::-1].copy())
    if source.status != "observed":
        raise RuntimeError(f"Face correction abstained: {source.status}")
    x, y, w, h = source.box

    def cheek_gap(image):
        y_channel = cv2.cvtColor(image, cv2.COLOR_RGB2YCrCb)[..., 0]
        vertical = slice(round(y + .52 * h), round(y + .68 * h))
        left = y_channel[vertical, round(x + .18 * w):round(x + .38 * w)]
        right = y_channel[vertical, round(x + .62 * w):round(x + .82 * w)]
        return abs(float(np.median(left)) - float(np.median(right)))

    panels = [("Authorized original", Image.fromarray(rgb))]
    metrics = {"original_cheek_luma_gap": cheek_gap(rgb), "methods": {}, "diagnostic_only": True}
    for label, multiscale in (("Edge-aware", False), ("Multi-scale", True)):
        times = []
        for _ in range(5):
            start = perf_counter()
            corrected, details = lift_face_shadow(rgb, source.box, multiscale=multiscale)
            times.append(perf_counter() - start)
        face = faces.inspect(corrected[..., ::-1].copy())
        delta = corrected.astype(np.int16) - rgb
        assert np.all(delta[..., 0] == delta[..., 1]) and np.all(delta[..., 1] == delta[..., 2])
        metrics["methods"][label] = {
            **details, "cheek_luma_gap": cheek_gap(corrected),
            "median_cpu_seconds": median(times), "sface_diagnostic": faces.similarity(source, face),
            "newly_clipped_pixels": int(np.count_nonzero((corrected.max(2) == 255) & (rgb.max(2) < 255))),
        }
        photo = Image.fromarray(corrected)
        photo.save(dest / ("multiscale_shadow.png" if multiscale else "edge_aware_shadow.png"))
        panels.append((label, photo))
    panels.append(("Prior Qwen - rejected", Image.open(prior / "qwen_lighting_corrected.png")))
    sheet = Image.new("RGB", (1200, 440), "#e7eaed")
    draw = ImageDraw.Draw(sheet)
    for index, (label, photo) in enumerate(panels):
        thumb = ImageOps.contain(photo.convert("RGB"), (280, 400))
        sheet.paste(thumb, (index * 300 + (300 - thumb.width) // 2, 8))
        draw.text((index * 300 + 8, 416), label, fill="#202830")
    sheet.save(dest / "sunlight_comparison.png")
    (dest / "sunlight_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    run()
