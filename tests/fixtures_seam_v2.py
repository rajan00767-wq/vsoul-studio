"""V13.3.13 §4 — the twelve seam fixtures.

The eight V13.3.13 fixtures established that gradient magnitude alone cannot
separate the classes. These twelve add the cases that decide whether a
pattern-aware detector actually generalizes, in particular the ones that defeat
a naive "repeated edges are safe" shortcut:

  - genuine seam INSIDE striped fabric
  - genuine seam INSIDE checked fabric
  - pattern phase discontinuity (stripes resume out of step)
  - multiple artificial seams
  - low-contrast partial seam

All geometry is a fraction of the canvas; no PA_04 colours or coordinates.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, List

import cv2
import numpy as np

H, W = 420, 360
GARMENT = (46, 58, 104)
LIGHT = (196, 204, 228)


@dataclass
class SeamFixtureV2:
    name: str
    kind: str          # "negative" = must not flag | "positive" = must flag
    description: str
    rgb: np.ndarray
    # Rows where a genuine seam exists (positives only), for coordinate export.
    truth_rows: List[int]


def _canvas() -> np.ndarray:
    return np.full((H, W, 3), GARMENT, dtype=np.uint8)


def _h_stripes(img: np.ndarray, period: int = 30, thick: int = 13, offset: int = 0) -> None:
    for y in range(offset, H, period):
        img[y: y + thick] = LIGHT


def _v_stripes(img: np.ndarray, period: int = 30, thick: int = 13) -> None:
    for x in range(0, W, period):
        img[:, x: x + thick] = LIGHT


def _check(img: np.ndarray, period: int = 26, thick: int = 10) -> None:
    for y in range(0, H, period):
        img[y: y + thick] = LIGHT
    for x in range(0, W, period):
        img[:, x: x + thick] = LIGHT


# ───────────────────────── negatives (must not flag) ─────────────────────────

def neg_horizontal_stripes() -> SeamFixtureV2:
    img = _canvas()
    _h_stripes(img)
    return SeamFixtureV2("neg_horizontal_stripes", "negative",
                         "Regular horizontal stripes, constant period and phase.", img, [])


def neg_vertical_stripes() -> SeamFixtureV2:
    img = _canvas()
    _v_stripes(img)
    return SeamFixtureV2("neg_vertical_stripes", "negative",
                         "Vertical stripes — no horizontal edges at all.", img, [])


def neg_checked_fabric() -> SeamFixtureV2:
    img = _canvas()
    _check(img)
    return SeamFixtureV2("neg_checked_fabric", "negative",
                         "Checked fabric: regular lattice in both axes.", img, [])


def neg_fabric_folds() -> SeamFixtureV2:
    img = _canvas().astype(np.float32)
    xs = np.arange(W)
    for cx, amp in ((70, 26), (165, 32), (268, 22)):
        img += (amp * np.exp(-((xs - cx) ** 2) / (2 * 38.0 ** 2)))[None, :, None]
    return SeamFixtureV2("neg_fabric_folds", "negative",
                         "Smooth draping shadows, no hard edges.",
                         np.clip(img, 0, 255).astype(np.uint8), [])


def neg_natural_shadow() -> SeamFixtureV2:
    img = _canvas().astype(np.float32)
    ys = np.arange(H)
    img -= (46 * np.exp(-((ys - H * 0.42) ** 2) / (2 * 13.0 ** 2)))[:, None, None]
    return SeamFixtureV2("neg_natural_shadow", "negative",
                         "Soft horizontal shadow band under a collar.",
                         np.clip(img, 0, 255).astype(np.uint8), [])


def neg_button_placket() -> SeamFixtureV2:
    img = _canvas()
    cx = W // 2
    img[:, cx - 13: cx + 13] = (30, 38, 74)
    for y in range(40, H - 30, 62):
        cv2.circle(img, (cx, y), 7, (18, 18, 22), -1)
    return SeamFixtureV2("neg_button_placket", "negative",
                         "Button placket: strong vertical structure only.", img, [])


# ───────────────────────── positives (must flag) ─────────────────────────

def pos_rectangular_crop_boundary() -> SeamFixtureV2:
    img = _canvas()
    y = int(H * 0.62)
    img[y:, :] = (211, 211, 211)
    return SeamFixtureV2("pos_rectangular_crop_boundary", "positive",
                         "Flat background below a straight full-width edge.", img, [y])


def pos_seam_in_striped_fabric() -> SeamFixtureV2:
    """A real composite seam hidden inside stripes.

    The stripe family continues, but at the seam row the fabric brightness jumps
    — an edge far stronger than the stripe edges themselves.
    """
    img = _canvas()
    _h_stripes(img)
    y = int(H * 0.55)
    img[y:] = (img[y:].astype(np.int32) + 70).clip(0, 255).astype(np.uint8)
    return SeamFixtureV2("pos_seam_in_striped_fabric", "positive",
                         "Brightness step across striped fabric: seam inside pattern.", img, [y])


def pos_seam_in_checked_fabric() -> SeamFixtureV2:
    img = _canvas()
    _check(img)
    y = int(H * 0.58)
    img[y:] = (img[y:].astype(np.int32) + 70).clip(0, 255).astype(np.uint8)
    return SeamFixtureV2("pos_seam_in_checked_fabric", "positive",
                         "Brightness step across checked fabric: seam inside pattern.", img, [y])


def pos_pattern_phase_discontinuity() -> SeamFixtureV2:
    """Stripes resume out of step — the pattern's rhythm breaks."""
    img = _canvas()
    y = int(H * 0.52)
    top = _canvas()
    _h_stripes(top, period=30, thick=13, offset=0)
    bot = _canvas()
    _h_stripes(bot, period=30, thick=13, offset=15)  # half-period phase shift
    img[:y] = top[:y]
    img[y:] = bot[y:]
    return SeamFixtureV2("pos_pattern_phase_discontinuity", "positive",
                         "Stripe phase jumps by half a period at the join.", img, [y])


def pos_multiple_seams() -> SeamFixtureV2:
    img = _canvas()
    ys = [int(H * 0.34), int(H * 0.56), int(H * 0.76)]
    for i, y in enumerate(ys):
        img[y:] = (img[y:].astype(np.int32) + 42).clip(0, 255).astype(np.uint8)
    return SeamFixtureV2("pos_multiple_seams", "positive",
                         "Three stacked brightness steps on plain fabric.", img, ys)


def pos_low_contrast_partial_seam() -> SeamFixtureV2:
    """A weak seam over part of the width — the case the 95 threshold missed."""
    img = _canvas()
    y = int(H * 0.52)
    x1, x2 = int(W * 0.18), int(W * 0.78)
    img[y:, x1:x2] = (img[y:, x1:x2].astype(np.int32) + 48).clip(0, 255).astype(np.uint8)
    return SeamFixtureV2("pos_low_contrast_partial_seam", "positive",
                         "Low-contrast step across ~60% of the width.", img, [y])


NEGATIVES: List[Callable[[], SeamFixtureV2]] = [
    neg_horizontal_stripes,
    neg_vertical_stripes,
    neg_checked_fabric,
    neg_fabric_folds,
    neg_natural_shadow,
    neg_button_placket,
]

POSITIVES: List[Callable[[], SeamFixtureV2]] = [
    pos_rectangular_crop_boundary,
    pos_seam_in_striped_fabric,
    pos_seam_in_checked_fabric,
    pos_pattern_phase_discontinuity,
    pos_multiple_seams,
    pos_low_contrast_partial_seam,
]


def all_fixtures() -> List[SeamFixtureV2]:
    return [f() for f in NEGATIVES] + [f() for f in POSITIVES]
