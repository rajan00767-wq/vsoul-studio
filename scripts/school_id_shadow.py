"""Bounded, luminance-only correction of an unevenly lit face."""

import cv2
import numpy as np


def lift_face_shadow(rgb, box, *, multiscale=False):
    """Lift dark illumination within a feathered, detector-local support."""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError("Expected uint8 RGB")
    x, y, width, height = map(float, box)
    if min(width, height) < 32 or not np.isfinite((x, y, width, height)).all():
        raise ValueError("Expected a reliable face box")
    source = rgb.astype(np.float32)
    luma = cv2.cvtColor(source, cv2.COLOR_RGB2YCrCb)[..., 0]
    rows, cols = np.ogrid[:rgb.shape[0], :rgb.shape[1]]
    distance = ((cols - x - width / 2) / (.67 * width)) ** 2 + ((rows - y - .57 * height) / (.79 * height)) ** 2
    sample = distance < .37
    if not np.any(sample):
        raise ValueError("Face box does not intersect the photograph")
    support = np.clip((1.35 - distance) / .85, 0, 1)
    support = (support * support * (3 - 2 * support)).astype(np.float32)
    # Estimate illumination at a reduced scale to avoid boosting fine texture.
    ratio = min(1.0, 160 / max(rgb.shape[:2]))
    reduced = cv2.resize(luma, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
    local = cv2.bilateralFilter(reduced, 0, 20, max(2, width * ratio * .045))
    if multiscale:
        broad = cv2.bilateralFilter(reduced, 0, 32, max(4, width * ratio * .13))
        local = .7 * local + .3 * broad
    field = cv2.resize(local, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    target = float(np.percentile(field[sample], 70))
    lift = np.clip((target - field - 5) * (.46 if multiscale else .34), 0, 24 if multiscale else 18)
    dark_confidence = np.clip((luma - 18) / 30, 0, 1)
    # Equal RGB offsets preserve channel differences. Leave bright or clipped
    # channels alone instead of changing chroma through additional clipping.
    lift = np.minimum(lift * support * dark_confidence, np.maximum(0, 254 - source.max(axis=2)))
    output = np.rint(source + lift[..., None]).astype(np.uint8)
    return output, {"target_luma": target, "max_lift": float(lift.max()),
                    "mean_face_lift": float(lift[sample].mean()),
                    "changed_pixels": int(np.count_nonzero(np.any(output != rgb, axis=2)))}
