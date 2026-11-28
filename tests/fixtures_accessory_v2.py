"""V13.3.13 §3 — ten additional accessory fixtures.

Targets the 653 px checked-shirt leak WITHOUT letting the fix reject patterned
accessories. The decisive pairs:

  neg_checked_garment     vs  pos_checked_bow
  neg_striped_garment     vs  pos_striped_bow
  neg_floral_garment      vs  pos_patterned_ribbon

In each pair the accessory carries the same kind of repeating pattern as the
garment negative, so any rule of the form "repeating pattern => garment" fails
the positives. What separates them is whether the pattern CONTINUES into the
surroundings or stops at the object's boundary.

Also covers the hardest colour cases: a dark accessory on dark hair, a white
ribbon on light clothing, an accessory fully surrounded by garment, and an
accessory sharing the garment's exact colour.

Reuses the §7 fixture scaffolding so the six original positives stay valid.
"""
from __future__ import annotations

from typing import Callable, List

import cv2
import numpy as np

from tests.fixtures_accessory import (
    AccessoryFixture,
    H,
    W,
    _base_portrait,
    _blank,
    _finish,
    _paint,
)


def _apply_check(img: np.ndarray, mask: np.ndarray, colour, period: int = 20, thick: int = 8) -> None:
    for y in range(0, img.shape[0], period):
        band = np.zeros(mask.shape, dtype=bool)
        band[y: y + thick] = True
        img[band & mask] = colour
    for x in range(0, img.shape[1], period):
        band = np.zeros(mask.shape, dtype=bool)
        band[:, x: x + thick] = True
        img[band & mask] = colour


def _apply_stripes(img: np.ndarray, mask: np.ndarray, colour, period: int = 18, thick: int = 8) -> None:
    for y in range(0, img.shape[0], period):
        band = np.zeros(mask.shape, dtype=bool)
        band[y: y + thick] = True
        img[band & mask] = colour


# ───────────────────────── negatives ─────────────────────────

def neg_checked_garment() -> AccessoryFixture:
    """The fixture that leaked 653 px: a check lattice across the garment."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (54, 66, 120))
    g = L["garment"] > 0
    _apply_check(L["rgb"], g, (196, 206, 230))
    return _finish("neg_checked_garment", "negative",
                   "Checked garment — lattice continues across the whole torso.", L)


def neg_striped_garment() -> AccessoryFixture:
    L = _blank()
    _base_portrait(L)
    _paint(L, (48, 60, 112))
    g = L["garment"] > 0
    _apply_stripes(L["rgb"], g, (210, 216, 236))
    return _finish("neg_striped_garment", "negative",
                   "Striped garment — stripes run the full torso width.", L)


def neg_floral_garment() -> AccessoryFixture:
    L = _blank()
    _base_portrait(L)
    _paint(L, (70, 80, 132))
    g = L["garment"] > 0
    rng = np.random.default_rng(20_13)
    ys, xs = np.where(g)
    for _ in range(70):
        i = int(rng.integers(0, len(ys)))
        col = tuple(int(c) for c in rng.integers(90, 250, size=3))
        cv2.circle(L["rgb"], (int(xs[i]), int(ys[i])), int(rng.integers(5, 12)), col, -1)
    L["rgb"][~g & (L["hair"] == 0) & (L["face"] == 0)] = (211, 211, 211)
    return _finish("neg_floral_garment", "negative",
                   "Floral printed garment — print covers the entire torso.", L)


def neg_dark_garment_vs_dark_hair() -> AccessoryFixture:
    L = _blank()
    _base_portrait(L)
    _paint(L, (44, 34, 31))
    return _finish("neg_dark_garment_vs_dark_hair", "negative",
                   "Dark garment nearly identical to hair; no colour separation.", L)


def neg_light_garment_near_white_collar() -> AccessoryFixture:
    """Light garment with a lighter collar — tests the white-ribbon cue's limits."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (206, 210, 218))
    collar = np.zeros((H, W), dtype=np.uint8)
    cv2.ellipse(collar, (W // 2, int(H * 0.49)), (int(W * 0.17), int(H * 0.05)), 0, 0, 180, 255, -1)
    L["rgb"][(collar > 0) & (L["garment"] > 0)] = (246, 246, 244)
    return _finish("neg_light_garment_near_white_collar", "negative",
                   "Near-white collar on light garment — bright but still garment.", L)


# ───────────────────────── positives ─────────────────────────

def pos_checked_bow() -> AccessoryFixture:
    """A checked BOW. Patterned, but its pattern stops at its own boundary."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (52, 64, 118))
    cx, cy = int(W * 0.72), int(H * 0.37)
    cv2.ellipse(L["acc"], (cx, cy), (int(W * 0.095), int(H * 0.05)), 0, 0, 360, 255, -1)
    acc = L["acc"] > 0
    L["rgb"][acc] = (222, 96, 110)
    _apply_check(L["rgb"], acc, (252, 240, 230), period=9, thick=4)
    return _finish("pos_checked_bow", "positive",
                   "Checked bow — repeating pattern confined to the ornament.", L)


def pos_striped_bow() -> AccessoryFixture:
    L = _blank()
    _base_portrait(L)
    _paint(L, (46, 58, 110))
    cx, cy = int(W * 0.29), int(H * 0.36)
    cv2.ellipse(L["acc"], (cx, cy), (int(W * 0.09), int(H * 0.048)), 0, 0, 360, 255, -1)
    acc = L["acc"] > 0
    L["rgb"][acc] = (90, 170, 220)
    _apply_stripes(L["rgb"], acc, (250, 250, 245), period=8, thick=4)
    return _finish("pos_striped_bow", "positive",
                   "Striped bow — stripe pattern confined to the ornament.", L)


def pos_patterned_ribbon() -> AccessoryFixture:
    """A genuine hair ribbon carrying a repeating motif."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (60, 72, 124))
    cx, cy = int(W * 0.71), int(H * 0.56)
    cv2.ellipse(L["acc"], (cx, cy), (int(W * 0.055), int(H * 0.085)), 0, 0, 360, 255, -1)
    acc = L["acc"] > 0
    L["rgb"][acc] = (236, 206, 92)
    rng = np.random.default_rng(7)
    ys, xs = np.where(acc)
    for _ in range(14):
        i = int(rng.integers(0, len(ys)))
        cv2.circle(L["rgb"], (int(xs[i]), int(ys[i])), 3, (120, 60, 150), -1)
    return _finish("pos_patterned_ribbon", "positive",
                   "Hair ribbon with a repeating motif — must not be rejected.", L)


def pos_accessory_surrounded_by_garment() -> AccessoryFixture:
    """An ornament fully enclosed by garment pixels, touching no hair."""
    L = _blank()
    _base_portrait(L)
    _paint(L, (50, 62, 116))
    cx, cy = int(W * 0.40), int(H * 0.66)
    cv2.circle(L["acc"], (cx, cy), int(W * 0.055), 255, -1)
    L["rgb"][L["acc"] > 0] = (240, 120, 60)
    return _finish("pos_accessory_surrounded_by_garment", "positive",
                   "Ornament entirely surrounded by garment, no hair contact.", L)


def pos_accessory_sharing_garment_colour() -> AccessoryFixture:
    """A bow in the garment's exact colour — colour gives zero signal."""
    L = _blank()
    _base_portrait(L)
    garment_rgb = (58, 70, 126)
    _paint(L, garment_rgb)
    cx, cy = int(W * 0.72), int(H * 0.39)
    cv2.ellipse(L["acc"], (cx, cy), (int(W * 0.09), int(H * 0.05)), 0, 0, 360, 255, -1)
    # Same hue, marginally different value so only a faint edge exists.
    L["rgb"][L["acc"] > 0] = (66, 79, 140)
    return _finish("pos_accessory_sharing_garment_colour", "positive",
                   "Bow sharing the garment's colour — separable only by boundary.", L)


NEGATIVES_V2: List[Callable[[], AccessoryFixture]] = [
    neg_checked_garment,
    neg_striped_garment,
    neg_floral_garment,
    neg_dark_garment_vs_dark_hair,
    neg_light_garment_near_white_collar,
]

POSITIVES_V2: List[Callable[[], AccessoryFixture]] = [
    pos_checked_bow,
    pos_striped_bow,
    pos_patterned_ribbon,
    pos_accessory_surrounded_by_garment,
    pos_accessory_sharing_garment_colour,
]


def all_fixtures_v2() -> List[AccessoryFixture]:
    return [f() for f in POSITIVES_V2] + [f() for f in NEGATIVES_V2]
