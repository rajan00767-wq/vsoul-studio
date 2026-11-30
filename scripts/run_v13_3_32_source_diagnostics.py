"""Screen the authorized batch and compare bounded lighting on two sources."""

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


def cheek_gap(rgb, box):
    x, y, width, height = box
    luma = cv2.cvtColor(rgb, cv2.COLOR_RGB2YCrCb)[..., 0]
    ys = slice(round(y + .52 * height), round(y + .68 * height))
    left = luma[ys, round(x + .18 * width):round(x + .38 * width)]
    right = luma[ys, round(x + .62 * width):round(x + .82 * width)]
    return abs(float(np.median(left)) - float(np.median(right)))


def run():
    destination = Path("outputs/production_acceptance/v13_3_32")
    intake = json.loads((destination / "validation_intake.json").read_bytes())["selected"]
    provider = face_provider()
    screening, lighting, panels = {}, {}, []
    lighting_inputs = {"16584.png", "85338.png", "codex-clipboard-69d34395-9bd6-458d-8b8d-4e26f8a3f8e4.png"}
    for row in intake:
        name, path = row["filename"], Path(row["path"])
        if hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Source changed: {name}")
        rgb = np.array(ImageOps.exif_transpose(Image.open(path)).convert("RGB"))
        face = provider.inspect(rgb[..., ::-1].copy(), embed=name in lighting_inputs)
        observed = {"status": face.status, "face_count": face.count, "confidence": face.confidence}
        screening[name] = observed
        if face.status != "observed":
            continue
        x, y, w, h = face.box
        dx, dy = face.landmarks[1] - face.landmarks[0]
        observed.update(shoulder_tilt=None, eye_line_roll_degrees=float(np.degrees(np.arctan2(dy, dx))),
                        face_height_px=float(h), cheek_luma_gap=cheek_gap(rgb, face.box))
        if name not in lighting_inputs:
            continue
        result = {"original_gap": observed["cheek_luma_gap"], "methods": {}}
        lighting[name] = result
        candidates = [("original", rgb)]
        for method in ("edge_aware", "multiscale"):
            times = []
            for _ in range(5):
                start = perf_counter()
                corrected, details = lift_face_shadow(rgb, face.box, multiscale=method == "multiscale")
                times.append(1000 * (perf_counter() - start))
            corrected_face = provider.inspect(corrected[..., ::-1].copy())
            result["methods"][method] = {**details, "gap": cheek_gap(corrected, face.box),
                                          "median_cpu_ms": median(times),
                                          "sface_diagnostic": provider.similarity(face, corrected_face)}
            Image.fromarray(corrected).save(destination / f"{path.stem}_{method}.png")
            candidates.append((method, corrected))
        box = (max(0, round(x - .25 * w)), max(0, round(y - .25 * h)),
               min(rgb.shape[1], round(x + 1.25 * w)), min(rgb.shape[0], round(y + 1.4 * h)))
        panels.append((path.stem[:20], box, candidates))
    (destination / "source_screening.json").write_text(json.dumps(screening, indent=2), encoding="utf-8")
    (destination / "new_lighting_metrics.json").write_text(json.dumps(lighting, indent=2), encoding="utf-8")
    if panels:
        sheet = Image.new("RGB", (900, 310 * len(panels)), "#e7eaed")
        draw = ImageDraw.Draw(sheet)
        for row, (label, box, candidates) in enumerate(panels):
            for col, (method, rgb) in enumerate(candidates):
                image = ImageOps.contain(Image.fromarray(rgb).crop(box), (286, 277))
                sheet.paste(image, (col * 300 + (300 - image.width) // 2, row * 310 + 4))
                draw.text((col * 300 + 8, row * 310 + 285), f"{label} | {method}", fill="#202830")
        sheet.save(destination / "new_lighting_comparison.png")


if __name__ == "__main__":
    run()
