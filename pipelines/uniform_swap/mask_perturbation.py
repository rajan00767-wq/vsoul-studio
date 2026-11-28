"""V13.3.13 §5 — deterministic semantic-mask perturbation fixtures.

Purpose: test accessory discovery against realistic segmentation instability
WITHOUT running any model. The measured instability this simulates is real:
SCHP hair IoU 0.9502 and BiSeNet hair IoU 0.9302 under a pure 25x20 px
translation, with accessory candidate recall collapsing 0.7979 -> 0.5447.

Every perturbation is seeded and reproducible, so a regression is a regression
and not a reroll. These are deliberately *adversarial but plausible*: each one
corresponds to a failure actually observed in the V13.3.x diagnostic masks.

Usage is measurement, not augmentation: perturb the semantic evidence, re-run
candidate discovery, and check that genuine accessories still survive and that
garment pixels still do not leak.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Perturbation:
    """A named, deterministic transform of a semantic mask."""

    name: str
    description: str
    apply: Callable[[np.ndarray, np.random.Generator], np.ndarray]


def _ellipse(k: int) -> np.ndarray:
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))


def erode_boundary(px: int) -> Perturbation:
    def f(m: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
        return cv2.erode(m.astype(np.uint8), _ellipse(2 * px + 1), iterations=1) > 0

    return Perturbation(
        f"erode_{px}px",
        f"Hair boundary under-segmented by {px}px, as when a soft matte is thresholded high.",
        f,
    )


def dilate_boundary(px: int) -> Perturbation:
    def f(m: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
        return cv2.dilate(m.astype(np.uint8), _ellipse(2 * px + 1), iterations=1) > 0

    return Perturbation(
        f"dilate_{px}px",
        f"Hair boundary over-segmented by {px}px, absorbing nearby garment or background.",
        f,
    )


def local_dropout(n_blobs: int, radius: int) -> Perturbation:
    """Punch holes in the hair mask — the measured 'hair support vanished' mode."""

    def f(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        ys, xs = np.where(m)
        if len(ys) == 0:
            return m.copy()
        out = m.astype(np.uint8)
        idx = rng.choice(len(ys), size=min(n_blobs, len(ys)), replace=False)
        for i in idx:
            cv2.circle(out, (int(xs[i]), int(ys[i])), radius, 0, -1)
        return out > 0

    return Perturbation(
        f"dropout_{n_blobs}x{radius}px",
        f"{n_blobs} circular holes of r={radius}px in the hair mask: local hair-support loss.",
        f,
    )


def positional_shift(dx: int, dy: int) -> Perturbation:
    def f(m: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
        M = np.float32([[1, 0, dx], [0, 1, dy]])
        h, w = m.shape[:2]
        return cv2.warpAffine(
            m.astype(np.uint8), M, (w, h), flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT, borderValue=0,
        ) > 0

    return Perturbation(
        f"shift_{dx}x{dy}y",
        f"Whole mask displaced by ({dx},{dy})px relative to the RGB it describes.",
        f,
    )


def fragment_braid(n_cuts: int, cut_height: int) -> Perturbation:
    """Sever the lower hair mass into pieces — the 'fragmented braid support' mode."""

    def f(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = m.astype(np.uint8).copy()
        ys, xs = np.where(m)
        if len(ys) == 0:
            return m.copy()
        # Cut only in the lower half of the hair mass, where braids hang.
        y_lo, y_hi = int(np.percentile(ys, 50)), int(ys.max())
        if y_hi <= y_lo:
            return m.copy()
        for _ in range(n_cuts):
            cy = int(rng.integers(y_lo, y_hi))
            out[max(0, cy - cut_height // 2): cy + cut_height // 2, :] = 0
        return out > 0

    return Perturbation(
        f"fragment_braid_{n_cuts}x{cut_height}px",
        f"{n_cuts} horizontal cuts of {cut_height}px through the lower hair mass.",
        f,
    )


def occlude_region(frac_x: Tuple[float, float], frac_y: Tuple[float, float], label: str) -> Perturbation:
    """Zero out a rectangle expressed relative to the MASK's own bounding box.

    Canvas-relative boxes were the first implementation and were wrong: a box
    aimed at "lateral hair" missed the hair entirely on a subject whose braid sat
    on the other side, so the perturbation silently became a no-op and tested
    nothing. Anchoring to the mask's extent makes it bite on any subject.
    """

    def f(m: np.ndarray, _rng: np.random.Generator) -> np.ndarray:
        out = m.copy()
        ys, xs = np.where(m)
        if len(ys) == 0:
            return out
        x0, x1b = int(xs.min()), int(xs.max())
        y0, y1b = int(ys.min()), int(ys.max())
        bw, bh = max(1, x1b - x0), max(1, y1b - y0)
        gx1, gx2 = x0 + int(frac_x[0] * bw), x0 + int(frac_x[1] * bw)
        gy1, gy2 = y0 + int(frac_y[0] * bh), y0 + int(frac_y[1] * bh)
        out[gy1:gy2, gx1:gx2] = False
        return out

    return Perturbation(
        f"occlude_{label}",
        f"Mask removed over its own-bbox-relative box x={frac_x} y={frac_y}: {label}.",
        f,
    )


def misclassify_as_clothing(frac: float) -> Perturbation:
    """Relabel a slice of hair as garment — the clothing-misclassification mode."""

    def f(m: np.ndarray, rng: np.random.Generator) -> np.ndarray:
        out = m.copy()
        ys, xs = np.where(m)
        if len(ys) == 0:
            return out
        n = int(len(ys) * frac)
        if n == 0:
            return out
        idx = rng.choice(len(ys), size=n, replace=False)
        out[ys[idx], xs[idx]] = False
        return out

    return Perturbation(
        f"misclassify_{int(frac * 100)}pct",
        f"{int(frac * 100)}% of hair pixels relabelled as garment.",
        f,
    )


def identity() -> Perturbation:
    return Perturbation("identity", "Unperturbed control.", lambda m, _r: m.copy())


def standard_suite() -> List[Perturbation]:
    """The §5 perturbation battery.

    Magnitudes are chosen to bracket the MEASURED instability rather than to be
    easy: a 4px boundary error and 8% misclassification are comparable to the
    ~5% hair-mask disagreement observed between two framings of one image.
    """
    return [
        identity(),
        erode_boundary(2),
        erode_boundary(4),
        dilate_boundary(2),
        dilate_boundary(4),
        local_dropout(6, 18),
        local_dropout(12, 24),
        positional_shift(3, 2),
        positional_shift(-4, 3),
        fragment_braid(2, 10),
        fragment_braid(3, 16),
        occlude_region((0.60, 0.80), (0.38, 0.52), "accessory_partial"),
        occlude_region((0.00, 0.35), (0.40, 0.60), "lateral_hair"),
        misclassify_as_clothing(0.05),
        misclassify_as_clothing(0.08),
    ]


def apply_suite(
    mask: np.ndarray, seed: int = 13_13, suite: List[Perturbation] | None = None
) -> Dict[str, np.ndarray]:
    """Apply every perturbation to `mask`, deterministically for a given seed."""
    suite = suite or standard_suite()
    out: Dict[str, np.ndarray] = {}
    for i, p in enumerate(suite):
        # Per-perturbation seed: adding one does not reshuffle the others.
        rng = np.random.default_rng(seed + 1000 * i)
        out[p.name] = p.apply(mask.astype(bool), rng)
    return out


def iou(a: np.ndarray, b: np.ndarray) -> float:
    union = int((a | b).sum())
    return float((a & b).sum()) / union if union else 1.0
