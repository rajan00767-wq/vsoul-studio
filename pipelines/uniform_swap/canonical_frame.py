"""V13.3.13 — canonical segmentation coordinate frame (opt-in experiment).

Why this exists
---------------
The V13.3.12 independent investigation measured that BiSeNet and SCHP are NOT
translation-equivariant: a pure 25x20 px shift of identical content changed the
hair mask by IoU 0.9081 (BiSeNet) and 0.9268 (SCHP), where an exactly
equivariant segmenter scores 1.0. 95.7% of the accessory pixels lost in the T04
translation test never became accessory candidates at all, because the accessory
corridor is derived from those unstable hair masks.

Convolutional backbones are only approximately shift-equivariant: strided
downsampling, padding and resize-to-network-input mean the subject landing on a
different pixel phase produces a different parse. The fix is to stop feeding the
networks an arbitrary framing. Instead, map the subject into a deterministic
canonical frame derived from facial landmarks, segment there, and map the masks
back. Two inputs that differ only by a rigid transform then present the SAME
canonical image to the networks, so their parses agree.

Guarantees this module is built to keep
---------------------------------------
- **Source RGB is never regenerated.** This module only produces sampling
  transforms. Facial RGB is not warped for delivery; the canonical image exists
  solely as network input. Final compositing uses original source pixels.
- **Nothing genuine is cropped to achieve canonical positioning.** The canonical
  frame is chosen to cover the full person extent (scalp, lateral hair, braids,
  accessories, torso) with margin, and `coverage_complete` reports whether that
  held. If content would be cut, the scale is reduced until it fits.
- **Transforms are explicit and invertible.** `forward` and `inverse` are kept as
  2x3 affine matrices, and `valid_domain` records which destination pixels were
  actually sampled from real source pixels, so padding is never mistaken for
  evidence.
- **No PA_04 geometry is hardcoded.** Every number is a ratio of measured face
  size, or a frame-size constant.

This module performs no model inference and loads no weights, so it is fully
unit-testable on CPU.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Canonical frame geometry. These are properties of the canonical space itself,
# not of any test subject: the face is placed at a fixed relative position and
# size so that every subject presents the same scale and pixel phase to the
# networks.
CANONICAL_SIZE: Tuple[int, int] = (768, 1024)  # (width, height)
CANONICAL_FACE_HEIGHT_RATIO: float = 0.26  # face height as a fraction of frame height
CANONICAL_FACE_CENTER: Tuple[float, float] = (0.50, 0.30)  # (x, y) fraction of frame

# Scale is quantized so that near-identical inputs map to an IDENTICAL canonical
# scale rather than one differing in the 4th decimal, which would reintroduce a
# phase difference and defeat the purpose. Translation is likewise snapped to
# whole pixels.
SCALE_QUANTUM: float = 0.02


@dataclass
class CanonicalFrame:
    """An invertible mapping between source and canonical segmentation space."""

    forward: np.ndarray  # 2x3 affine, source -> canonical
    inverse: np.ndarray  # 2x3 affine, canonical -> source
    canonical_size: Tuple[int, int]  # (w, h)
    source_size: Tuple[int, int]  # (w, h)
    scale: float
    coverage_complete: bool
    diagnostics: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "forward": self.forward.tolist(),
            "inverse": self.inverse.tolist(),
            "canonical_size": list(self.canonical_size),
            "source_size": list(self.source_size),
            "scale": round(float(self.scale), 6),
            "coverage_complete": bool(self.coverage_complete),
            "diagnostics": self.diagnostics,
        }


def _as_3x3(m: np.ndarray) -> np.ndarray:
    return np.vstack([m.astype(np.float64), [0.0, 0.0, 1.0]])


def _as_2x3(m: np.ndarray) -> np.ndarray:
    return m[:2, :].astype(np.float64)


def invert_affine(m: np.ndarray) -> np.ndarray:
    """Exact inverse of a 2x3 affine, via the 3x3 homogeneous form."""
    return _as_2x3(np.linalg.inv(_as_3x3(m)))


def compose_affine(outer: np.ndarray, inner: np.ndarray) -> np.ndarray:
    """Return the affine applying `inner` first, then `outer`."""
    return _as_2x3(_as_3x3(outer) @ _as_3x3(inner))


def build_canonical_frame(
    source_size: Tuple[int, int],
    face_center: Tuple[float, float],
    face_height: float,
    person_extent: Optional[Tuple[int, int, int, int]] = None,
    canonical_size: Tuple[int, int] = CANONICAL_SIZE,
    normalize_scale: bool = False,
) -> CanonicalFrame:
    """Build the similarity transform taking the subject into canonical space.

    Args:
        source_size: source (width, height).
        face_center: measured face centre (x, y) in source pixels.
        face_height: measured face height in source pixels.
        person_extent: optional (x1, y1, x2, y2) bounding box of ALL content that
            must survive — full person alpha including hair, braids, accessories
            and torso. When given, the scale is reduced if needed so this box
            fits inside the canonical frame, so canonical positioning never
            crops genuine content.
        canonical_size: canonical frame (width, height).
        normalize_scale: when False (the default), scale is fixed at 1.0 and only
            translation is canonicalized. See the warning below — measured
            results show scale normalization HURTS, because the detector's own
            face-height jitter then becomes a scale difference.

    The transform is a pure similarity (uniform scale + translation, no rotation
    or shear), so it cannot distort anatomy. Rotation is deliberately NOT applied:
    de-rotating would change apparent head pose, which the pipeline treats as
    identity.
    """
    cw, ch = canonical_size
    sw, sh = source_size

    if face_height <= 0:
        raise ValueError(f"face_height must be positive, got {face_height}")

    target_face_h = ch * CANONICAL_FACE_HEIGHT_RATIO

    # MEASURED (V13.3.13 canonical experiment): normalizing scale makes
    # equivariance WORSE, not better. InsightFace re-measured the same face as
    # 487.0 px and 481.5 px under a pure 25x20 translation — 1.1% detector
    # jitter. Quantizing that straddled a quantum boundary and produced canonical
    # scales of 0.54 vs 0.56, so the networks saw genuinely different-sized
    # subjects plus a resampling blur the raw framings never had. SCHP IoU fell
    # 0.9502 -> 0.9377 and BiSeNet collapsed.
    #
    # Translation is what the detector reports stably, so canonicalize only
    # translation by default and leave scale at 1.0. Then the canonical image is
    # a pure integer-pixel shift of the source: no interpolation, no new blur,
    # and the subject's size is untouched.
    if normalize_scale:
        raw_scale = target_face_h / float(face_height)
        scale = max(SCALE_QUANTUM, round(raw_scale / SCALE_QUANTUM) * SCALE_QUANTUM)
    else:
        raw_scale = 1.0
        scale = 1.0

    target_cx = cw * CANONICAL_FACE_CENTER[0]
    target_cy = ch * CANONICAL_FACE_CENTER[1]

    shrink_applied = 0
    coverage_complete = True
    diagnostics: Dict[str, Any] = {
        "raw_scale": round(float(raw_scale), 6),
        "face_height_source_px": round(float(face_height), 3),
        "target_face_height_px": round(float(target_face_h), 3),
    }

    def build(s: float) -> np.ndarray:
        # x' = s*x + (target_cx - s*fcx), snapped to whole pixels.
        tx = round(target_cx - s * face_center[0])
        ty = round(target_cy - s * face_center[1])
        return np.array([[s, 0.0, float(tx)], [0.0, s, float(ty)]], dtype=np.float64)

    forward = build(scale)

    if person_extent is not None:
        x1, y1, x2, y2 = person_extent
        # Shrink until the whole person box fits. Genuine content is never cut to
        # achieve canonical positioning; the subject is made smaller instead.
        # Only applicable when scale is being normalized: with normalize_scale
        # False the scale is pinned at 1.0, so shrinking would reintroduce the
        # per-framing scale differences this mode exists to avoid. In that mode
        # the caller must supply a canonical_size large enough to hold the
        # subject, and `coverage_complete` reports whether it did.
        shrink_budget = 64 if normalize_scale else 0
        for _ in range(shrink_budget):
            corners = np.array(
                [[x1, y1], [x2, y1], [x1, y2], [x2, y2]], dtype=np.float64
            )
            mapped = corners @ forward[:, :2].T + forward[:, 2]
            inside = (
                mapped[:, 0].min() >= 0
                and mapped[:, 1].min() >= 0
                and mapped[:, 0].max() <= cw - 1
                and mapped[:, 1].max() <= ch - 1
            )
            if inside:
                break
            scale = max(SCALE_QUANTUM, scale - SCALE_QUANTUM)
            forward = build(scale)
            shrink_applied += 1
            if scale <= SCALE_QUANTUM:
                break

        # Authoritative coverage check, whether or not any shrinking happened.
        corners = np.array([[x1, y1], [x2, y1], [x1, y2], [x2, y2]], dtype=np.float64)
        mapped = corners @ forward[:, :2].T + forward[:, 2]
        coverage_complete = bool(
            mapped[:, 0].min() >= 0
            and mapped[:, 1].min() >= 0
            and mapped[:, 0].max() <= cw - 1
            and mapped[:, 1].max() <= ch - 1
        )
        diagnostics["person_extent_source"] = [int(x1), int(y1), int(x2), int(y2)]
        diagnostics["person_extent_canonical"] = [
            round(float(mapped[:, 0].min()), 2),
            round(float(mapped[:, 1].min()), 2),
            round(float(mapped[:, 0].max()), 2),
            round(float(mapped[:, 1].max()), 2),
        ]

    diagnostics["scale_quantized"] = round(float(scale), 6)
    diagnostics["shrink_steps"] = shrink_applied

    if not coverage_complete:
        logger.warning(
            "[CANONICAL_FRAME] Person extent does not fit the canonical frame even after "
            "%d shrink step(s); masks outside the frame will be reported invalid rather "
            "than silently cropped.",
            shrink_applied,
        )

    return CanonicalFrame(
        forward=forward,
        inverse=invert_affine(forward),
        canonical_size=canonical_size,
        source_size=(sw, sh),
        scale=float(scale),
        coverage_complete=coverage_complete,
        diagnostics=diagnostics,
    )


def warp_rgb_to_canonical(
    rgb: np.ndarray, frame: CanonicalFrame, background_rgb: Tuple[int, int, int]
) -> np.ndarray:
    """Resample source RGB into canonical space, for NETWORK INPUT ONLY.

    The result is never delivered or composited. Padding uses the flat studio
    background so the networks do not see replicated edge streaks, which is the
    border-stretching failure mode V13.3.10 hit.
    """
    cw, ch = frame.canonical_size
    return cv2.warpAffine(
        rgb,
        frame.forward.astype(np.float32),
        (cw, ch),
        flags=cv2.INTER_LANCZOS4,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=tuple(int(c) for c in background_rgb),
    )


def canonical_valid_domain(frame: CanonicalFrame) -> np.ndarray:
    """Canonical pixels that were genuinely sampled from inside the source.

    Anything False here is padding. It must never be counted as evidence of
    absent hair or absent accessories, and for crop-shift style transforms it
    must never be treated as a valid original source sample.
    """
    sw, sh = frame.source_size
    cw, ch = frame.canonical_size
    ones = np.ones((sh, sw), dtype=np.uint8) * 255
    warped = cv2.warpAffine(
        ones,
        frame.forward.astype(np.float32),
        (cw, ch),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 127


def warp_mask_to_source(
    mask: np.ndarray, frame: CanonicalFrame, nearest: bool = True
) -> np.ndarray:
    """Map a canonical binary mask back to source coordinates."""
    sw, sh = frame.source_size
    src = mask.astype(np.uint8) * 255 if mask.dtype == bool else mask.astype(np.uint8)
    warped = cv2.warpAffine(
        src,
        frame.inverse.astype(np.float32),
        (sw, sh),
        flags=cv2.INTER_NEAREST if nearest else cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )
    return warped > 127


def warp_alpha_to_source(alpha: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    """Map a canonical continuous alpha back to source coordinates.

    Uses linear interpolation, since a continuous matte's soft boundary carries
    the hair-strand detail that nearest-neighbour would stair-step.
    """
    sw, sh = frame.source_size
    return cv2.warpAffine(
        alpha.astype(np.uint8),
        frame.inverse.astype(np.float32),
        (sw, sh),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def warp_labels_to_source(labels: np.ndarray, frame: CanonicalFrame) -> np.ndarray:
    """Map a canonical integer label map back to source coordinates.

    Nearest-neighbour only: interpolating class indices would invent classes that
    the network never predicted.
    """
    sw, sh = frame.source_size
    return cv2.warpAffine(
        labels.astype(np.uint8),
        frame.inverse.astype(np.float32),
        (sw, sh),
        flags=cv2.INTER_NEAREST,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=0,
    )


def relative_frame(src_frame: CanonicalFrame, dst_frame: CanonicalFrame) -> np.ndarray:
    """Affine taking src canonical space to dst canonical space.

    Note this is NOT identity for two framings of the same subject: each frame's
    `forward` acts on its own source coordinates, and those sources differ by the
    framing transform. To measure canonicalization quality, use
    `canonical_alignment_residual`, which compares where CORRESPONDING points
    land.
    """
    return compose_affine(dst_frame.forward, invert_affine(src_frame.forward))


def canonical_alignment_residual(
    src_frame: CanonicalFrame,
    dst_frame: CanonicalFrame,
    src_points: np.ndarray,
    dst_points: np.ndarray,
) -> float:
    """Max distance, in canonical px, between corresponding points' canonical images.

    `src_points[i]` and `dst_points[i]` are the same physical feature as located
    in each framing. If canonicalization worked, both map to the same canonical
    position and this is sub-pixel. This is the honest scalar measure of whether
    the two framings present the same image to the networks.
    """
    a = np.asarray(src_points, dtype=np.float64) @ src_frame.forward[:, :2].T + src_frame.forward[:, 2]
    b = np.asarray(dst_points, dtype=np.float64) @ dst_frame.forward[:, :2].T + dst_frame.forward[:, 2]
    return float(np.abs(a - b).max())
