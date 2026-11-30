"""Prepare one hash-bound reference candidate for operator review."""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
EVIDENCE = ROOT / "outputs/production_acceptance"
SOURCE = EVIDENCE / "v13_3_25/pilot-2956c4c3ca236ec2/uniform_reference.png"
DEST = EVIDENCE / "v13_3_36"
EXPECTED = "f15d4a4b48da2b67c14c9e54bfe7098601e2e244bdd0d9cad39901cbced783e9"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare():
    if digest(SOURCE) != EXPECTED:
        raise ValueError("Unexpected uniform reference")
    original = np.asarray(Image.open(SOURCE).convert("RGB"))
    height, width = original.shape[:2]
    y, x = np.mgrid[:height, :width].astype(np.float32)
    badge = np.zeros((height, width), np.uint8)
    cv2.fillConvexPoly(badge, np.array([(493, 433), (590, 436), (589, 535), (491, 534)]), 255)

    # Align the nearby plaid before estimating warp and weft from visible pocket fabric.
    slope_x, slope_y = .075, .052
    center_x, center_y = 540, 480
    rx = x - slope_x * (y - center_y)
    ry = y + slope_y * (x - center_x)
    area = np.s_[396:545, 467:605]
    aligned = cv2.remap(original, rx, ry, cv2.INTER_LINEAR)
    known = cv2.remap(badge, rx, ry, cv2.INTER_NEAREST)[area] == 0
    samples = np.maximum(aligned[area].astype(np.float32), 1)
    weft = np.ones_like(samples[:, :1])
    for _ in range(20):
        warp = np.nanmedian(np.where(known[..., None], samples / weft, np.nan), axis=0)
        weft = np.nanmedian(np.where(known[..., None], samples / np.maximum(warp, 1), np.nan),
                            axis=1, keepdims=True)
    aligned[area] = np.rint(np.clip(weft * warp, 0, 255)).astype(np.uint8)
    determinant = 1 + slope_x * slope_y
    ix = center_x + ((x - center_x) + slope_x * (y - center_y)) / determinant
    iy = center_y + ((y - center_y) - slope_y * (x - center_x)) / determinant
    rebuilt = cv2.remap(aligned, ix, iy, cv2.INTER_LINEAR)
    blend = np.minimum(cv2.distanceTransform(badge, cv2.DIST_L2, 5) / 3, 1)[..., None]
    candidate = np.rint(original * (1 - blend) + rebuilt * blend).astype(np.uint8)
    changed = np.any(candidate != original, axis=2)
    if np.any(changed & (badge == 0)):
        raise RuntimeError("Reference pixels outside the badge area changed")

    DEST.mkdir(parents=True, exist_ok=True)
    file = DEST / "uniform_badge_free_PROPOSED.png"
    Image.fromarray(candidate).save(file)
    Image.fromarray(badge).save(DEST / "reference_edit_mask.png")
    sheet = Image.new("RGB", (860, 500), "#eeeeee")
    draw = ImageDraw.Draw(sheet)
    for i, (label, pixels) in enumerate((("Original reference", original), ("Proposed reference", candidate))):
        offset = i * 430
        draw.text((offset + 10, 8), label, fill="black")
        photo = Image.fromarray(pixels)
        sheet.paste(photo.resize((190, 243), Image.Resampling.LANCZOS), (offset + 10, 30))
        sheet.paste(photo.crop((449, 375, 620, 565)).resize((205, 228), Image.Resampling.LANCZOS),
                    (offset + 215, 30))
    sheet.crop((0, 0, 860, 283)).save(DEST / "reference_review.png")
    receipt = {
        "status": "pending_operator_approval",
        "original": str(SOURCE.relative_to(ROOT)),
        "candidate": file.name,
        "original_sha256": EXPECTED,
        "candidate_sha256": digest(file),
        "dimensions": [width, height],
        "changed_pixels": int(changed.sum()),
        "changed_pixels_outside_badge_region": 0,
    }
    (DEST / "reference_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")


if __name__ == "__main__":
    prepare()
