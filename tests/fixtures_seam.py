"""V13.3.13 §7 — seam-detector fixtures.

The V13.3.13 threshold change raised the internal-seam mean-gradient cutoff from
45 to 95, justified by the claim that "true rectangular crop seams have mean
gradient typically >120, internal uniform fabric gradients are 45-90". That
claim was asserted against two PA_04 scratch images and never tested, so these
fixtures measure it.

NEGATIVES (must NOT be flagged) are things that legitimately appear inside a
real garment: fabric folds, checked and striped patterns, shadow bands.
POSITIVES (must be flagged) are genuine defects: a hard horizontal composite
seam, a rectangular crop boundary, and a partial garment discontinuity.

The measurement extracts the same statistic the validator computes — the mean
absolute vertical step over the pixels exceeding 35 in a row with a run at least
30% of the scan width — so a fixture's number is directly comparable to the
threshold.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List, Tuple

import cv2
import numpy as np

H, W = 420, 360
GARMENT = (46, 58, 104)


@dataclass
class SeamFixture:
    name: str
    kind: str  # "negative" = must pass, "positive" = must be flagged
    description: str
    rgb: np.ndarray


def _garment_canvas() -> np.ndarray:
    return np.full((H, W, 3), GARMENT, dtype=np.uint8)


# ───────────────────────── negatives ─────────────────────────

def neg_fabric_folds() -> SeamFixture:
    """Soft vertical shading from cloth draping — broad, smooth gradients."""
    img = _garment_canvas().astype(np.float32)
    xs = np.arange(W)
    for cx, amp in ((70, 26), (165, 32), (268, 22)):
        img += (amp * np.exp(-((xs - cx) ** 2) / (2 * 38.0 ** 2)))[None, :, None]
    ys = np.arange(H)
    img += (10 * np.sin(ys / 55.0))[:, None, None]
    return SeamFixture("neg_fabric_folds", "negative",
                       "Smooth draping shadows across the garment.",
                       np.clip(img, 0, 255).astype(np.uint8))


def neg_checked_pattern() -> SeamFixture:
    """A check: many horizontal edges, but each is a pattern line, not a seam."""
    img = _garment_canvas()
    light = (178, 192, 220)
    for y in range(0, H, 22):
        img[y: y + 6] = light
    for x in range(0, W, 22):
        img[:, x: x + 6] = light
    return SeamFixture("neg_checked_pattern", "negative",
                       "Checked shirt: regular light grid over dark fabric.", img)


def neg_horizontal_stripes() -> SeamFixture:
    """Bold horizontal stripes — the hardest negative, edges span full width."""
    img = _garment_canvas()
    for y in range(0, H, 30):
        img[y: y + 14] = (206, 212, 230)
    return SeamFixture("neg_horizontal_stripes", "negative",
                       "Wide horizontal stripes spanning the full garment width.", img)


def neg_shadow_band() -> SeamFixture:
    """A soft shadow band under a collar or sleeve."""
    img = _garment_canvas().astype(np.float32)
    ys = np.arange(H)
    band = 46 * np.exp(-((ys - H * 0.42) ** 2) / (2 * 13.0 ** 2))
    img -= band[:, None, None]
    return SeamFixture("neg_shadow_band", "negative",
                       "Soft horizontal shadow band across the chest.",
                       np.clip(img, 0, 255).astype(np.uint8))


def neg_placket_and_buttons() -> SeamFixture:
    """Central placket with buttons: strong but vertical and narrow."""
    img = _garment_canvas()
    cx = W // 2
    img[:, cx - 13: cx + 13] = (30, 38, 74)
    for y in range(40, H - 30, 62):
        cv2.circle(img, (cx, y), 7, (18, 18, 22), -1)
    return SeamFixture("neg_placket_and_buttons", "negative",
                       "Button placket — strong vertical structure, no horizontal seam.", img)


# ───────────────────────── positives ─────────────────────────

def pos_hard_composite_seam() -> SeamFixture:
    """A hard horizontal step: the composite seam the check exists to catch."""
    img = _garment_canvas()
    img[int(H * 0.55):] = (150, 158, 186)
    return SeamFixture("pos_hard_composite_seam", "positive",
                       "Hard full-width horizontal step between two fabric renders.", img)


def pos_rectangular_crop_boundary() -> SeamFixture:
    """A pasted rectangle: background value abutting garment on a straight line."""
    img = _garment_canvas()
    img[int(H * 0.62):, :] = (211, 211, 211)
    return SeamFixture("pos_rectangular_crop_boundary", "positive",
                       "Unsegmented rectangular crop: flat background below a straight edge.", img)


def pos_partial_discontinuity() -> SeamFixture:
    """A seam across part of the width — a partial garment discontinuity."""
    img = _garment_canvas()
    y = int(H * 0.52)
    img[y:, int(W * 0.18): int(W * 0.78)] = (156, 150, 120)
    return SeamFixture("pos_partial_discontinuity", "positive",
                       "Abrupt step across ~60% of the garment width.", img)


NEGATIVES: List[Callable[[], SeamFixture]] = [
    neg_fabric_folds,
    neg_checked_pattern,
    neg_horizontal_stripes,
    neg_shadow_band,
    neg_placket_and_buttons,
]

POSITIVES: List[Callable[[], SeamFixture]] = [
    pos_hard_composite_seam,
    pos_rectangular_crop_boundary,
    pos_partial_discontinuity,
]


def all_fixtures() -> List[SeamFixture]:
    return [f() for f in NEGATIVES] + [f() for f in POSITIVES]


def measure_seam_statistic(
    rgb: np.ndarray, skip_top_frac: float = 0.25, span_frac: float = 0.30
) -> Tuple[float, int]:
    """Replicate the validator's internal-seam statistic over a whole image.

    Returns (max qualifying row mean gradient, number of qualifying rows). A row
    qualifies when its >35 step pixels form a run of at least `span_frac` of the
    width — the same gate the validator applies before comparing to the
    threshold.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    step = np.abs(gray[2:, :].astype(float) - gray[:-2, :].astype(float))
    min_span = int(span_frac * rgb.shape[1])
    skip = max(0, int(skip_top_frac * step.shape[0]))
    best, count = 0.0, 0
    for ry in range(skip, step.shape[0]):
        row_s = step[ry] > 35.0
        if not np.any(row_s):
            continue
        runs = np.diff(
            np.where(np.concatenate(([row_s[0]], row_s[:-1] != row_s[1:], [True])))[0]
        )[::2]
        if len(runs) == 0 or max(runs) < min_span:
            continue
        m = float(np.mean(step[ry, row_s]))
        count += 1
        best = max(best, m)
    return best, count
