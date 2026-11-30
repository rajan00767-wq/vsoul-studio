"""Compare conservative edge candidates using only pinned photographic caches."""

import hashlib
import json
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageOps

from v13_3_26_delivery import composite, normalized_alpha, validate_background
from v13_3_27_edges import decontaminate

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "outputs/production_acceptance/v13_3_25"
DEST = CACHE.parent / "v13_3_27"


def main():
    DEST.mkdir(exist_ok=True)
    inventory = json.loads((CACHE / "verified_outputs.json").read_bytes())
    report = {}
    sheet = Image.new("RGB", (1080, 300 * len(inventory)), "#f5f5f5")
    draw = ImageDraw.Draw(sheet)
    for row, (case, entry) in enumerate(inventory.items()):
        start = perf_counter()
        paths = [CACHE / case / name for name in ("raw.png", "foreground_alpha.png")]
        for path in paths:
            if hashlib.sha256(path.read_bytes()).hexdigest() != entry["files"][path.name]["sha256"]:
                raise ValueError(f"Cache changed: {path}")
        with Image.open(paths[0]) as image, Image.open(paths[1]) as matte:
            rgb, alpha = np.asarray(image.convert("RGB")), np.asarray(matte)
        updated, metrics = decontaminate(rgb, alpha)
        w = normalized_alpha(alpha)
        assert np.array_equal(rgb[w >= .995], updated[w >= .995])
        out = DEST / case
        out.mkdir(exist_ok=True)
        for col, background in enumerate(("white", "blue", "green", "transparent")):
            for arm, color in enumerate((rgb, updated)):
                photo = composite(color, alpha, background)
                assert validate_background(photo, alpha, background)
                photo.save(out / f"{background}_{'after' if arm else 'before'}.png")
                if background != "transparent":
                    x, y = 180 * (col * 2 + arm), 300 * row
                    view = ImageOps.contain(photo, (174, 268))
                    sheet.paste(view, (x + (180-view.width)//2, y+23))
                    draw.text((x + 4, y + 4), f"{case[6:10]} {background} {'after' if arm else 'before'}", fill="#222")
        changes = np.max(np.abs(updated.astype(np.int16) - rgb), axis=2).astype(np.float32)
        height, width = changes.shape
        if changes.any():
            concentration = cv2.boxFilter(changes, -1, (56, 56), normalize=False)
            yy, xx = np.unravel_index(concentration[:max(1, int(.6 * height))].argmax(),
                                     concentration[:max(1, int(.6 * height))].shape)
            left = min(max(0, xx - 64), max(0, width - 128))
            top = min(max(0, yy - 64), max(0, height - 128))
            box = (left, top, min(width, left + 128), min(height, top + 128))
            detail = Image.new("RGB", (768, 282), "#f5f5f5")
            labels = ImageDraw.Draw(detail)
            for i, arm in enumerate(("before", "after")):
                with Image.open(out / f"blue_{arm}.png") as photo:
                    detail.paste(photo.crop(box).resize((384, 256)), (i * 384, 25))
                labels.text((i * 384 + 8, 6), f"Blue {arm} · same region", fill="#222")
            detail.save(out / "blue_edge_detail.png")
            metrics["detail_crop"] = list(map(int, box))
        metrics["opaque_pixels_unchanged"] = True
        metrics["alpha_unchanged"] = True
        metrics["cached_replay_seconds"] = perf_counter() - start
        report[case] = metrics
    sheet.save(DEST / "edge_comparison.png")
    (DEST / "edge_metrics.json").write_text(json.dumps(report, indent=2) + "\n")


if __name__ == "__main__":
    main()
