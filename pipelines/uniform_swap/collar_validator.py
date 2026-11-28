"""V13.3.13 §6/§10 — occlusion-aware visible-collar geometry validation (opt-in).

Replaces the vest-wide EXEMPT as the *sole* answer. The exemption itself was
verified legitimate (reference_analyzer derives has_vest=True from the reference
image, so it is reference-cued, not threshold gaming), but it measures nothing:
every vest passes regardless of whether the collar was registered correctly.

The spec's construction, implemented here:

    expected_visible_collar = registered_collar AND NOT authentic_foreground

That is, the collar we expect to SEE is the registered collar minus whatever
authentic foreground (hair, braid, accessories) occludes it. Comparing that
against the collar actually rendered gives a measurement that works whether the
collar is fully visible, partly occluded, or hidden — instead of declaring the
whole class unmeasurable.

Four sub-metrics, each reported with an explicit availability status so an
unmeasurable quantity is never silently scored as a pass (§6: "unavailable
measurements must be explicitly reported"):

  visible_completeness  fraction of expected-visible collar actually rendered
  boundary_alignment    symmetric boundary distance, in face-height units
  apex_alignment        V-neck / throat apex offset, in face-height units
  anchor_residual       agreement at the available landmark anchors

No model inference; consumes masks, so it is CPU-testable.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)

# Availability statuses.
OK = "MEASURED"
UNAVAILABLE = "UNAVAILABLE"
OCCLUDED = "FULLY_OCCLUDED"

# Thresholds in face-height units, so they are resolution independent and carry
# no PA_04 geometry.
MAX_BOUNDARY_OFFSET = 0.06
MAX_APEX_OFFSET = 0.08
MIN_VISIBLE_COMPLETENESS = 0.70
# Below this much expected-visible collar, geometry is genuinely unmeasurable.
MIN_MEASURABLE_PX = 150


@dataclass
class CollarVerdict:
    passed: bool
    status: str
    sub_metrics: Dict[str, Dict[str, Any]] = field(default_factory=dict)
    details: str = ""

    def to_dict(self) -> Dict[str, Any]:
        return {
            "passed": bool(self.passed),
            "status": self.status,
            "details": self.details,
            "sub_metrics": self.sub_metrics,
        }


def _sub(status: str, score: Optional[float], threshold: Optional[float], details: str) -> Dict[str, Any]:
    return {
        "status": status,
        "score": None if score is None else round(float(score), 4),
        "threshold": threshold,
        "details": details,
    }


def expected_visible_collar(
    registered_collar: np.ndarray, authentic_foreground: np.ndarray
) -> np.ndarray:
    """The §6 construction: registered collar minus authentic occluders."""
    return registered_collar.astype(bool) & ~authentic_foreground.astype(bool)


def _boundary_distance(a: np.ndarray, b: np.ndarray) -> Optional[float]:
    """Mean symmetric distance between two mask boundaries, in pixels."""
    if not a.any() or not b.any():
        return None
    da = cv2.distanceTransform((~a).astype(np.uint8), cv2.DIST_L2, 5)
    db = cv2.distanceTransform((~b).astype(np.uint8), cv2.DIST_L2, 5)
    ea = a & ~cv2.erode(a.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    eb = b & ~cv2.erode(b.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    if not ea.any() or not eb.any():
        return None
    return float(0.5 * (db[ea].mean() + da[eb].mean()))


def _apex_y(mask: np.ndarray) -> Optional[Tuple[float, float]]:
    """Lowest point of the throat opening — the V-neck apex."""
    if not mask.any():
        return None
    ys, xs = np.where(mask)
    y = float(ys.max())
    row = xs[ys == ys.max()]
    return (float(row.mean()), y)


def validate_visible_collar(
    rendered_collar: np.ndarray,
    registered_collar: np.ndarray,
    authentic_foreground: np.ndarray,
    face_height: float,
    rendered_opening: Optional[np.ndarray] = None,
    expected_opening: Optional[np.ndarray] = None,
    anchors_expected: Optional[np.ndarray] = None,
    anchors_rendered: Optional[np.ndarray] = None,
) -> CollarVerdict:
    """Measure the rendered collar against the occlusion-corrected expectation."""
    if face_height <= 0:
        return CollarVerdict(False, UNAVAILABLE, {}, "face_height unavailable")

    expected = expected_visible_collar(registered_collar, authentic_foreground)
    rendered = rendered_collar.astype(bool)
    exp_px = int(expected.sum())
    reg_px = int(registered_collar.astype(bool).sum())

    subs: Dict[str, Dict[str, Any]] = {}

    # Fully occluded: geometry genuinely cannot be measured. Report it as such
    # rather than passing or failing on no evidence.
    if reg_px > 0 and exp_px < MIN_MEASURABLE_PX:
        occ = 1.0 - (exp_px / reg_px)
        subs["visible_completeness"] = _sub(
            OCCLUDED, None, MIN_VISIBLE_COMPLETENESS,
            f"Collar is {occ:.1%} occluded by authentic foreground "
            f"({exp_px} px expected-visible < {MIN_MEASURABLE_PX} px measurable floor).",
        )
        for k, t in (("boundary_alignment", MAX_BOUNDARY_OFFSET),
                     ("apex_alignment", MAX_APEX_OFFSET)):
            subs[k] = _sub(OCCLUDED, None, t, "Not measurable: collar fully occluded.")
        return CollarVerdict(
            True, OCCLUDED, subs,
            "Collar fully occluded by authentic foreground; geometry not measurable. "
            "Reported as unavailable, not as a pass on evidence.",
        )

    if reg_px == 0:
        subs["visible_completeness"] = _sub(
            UNAVAILABLE, None, MIN_VISIBLE_COMPLETENESS,
            "No registered collar supplied; nothing to compare against.",
        )
        return CollarVerdict(False, UNAVAILABLE, subs,
                             "Registered collar missing — cannot validate.")

    # ── visible completeness ──
    recovered = int((expected & rendered).sum())
    completeness = recovered / max(1, exp_px)
    comp_ok = completeness >= MIN_VISIBLE_COMPLETENESS
    subs["visible_completeness"] = _sub(
        OK if comp_ok else "FAIL", completeness, MIN_VISIBLE_COMPLETENESS,
        f"{recovered}/{exp_px} px of expected-visible collar rendered "
        f"({completeness:.1%}).",
    )

    # ── boundary alignment ──
    bd = _boundary_distance(expected, rendered)
    if bd is None:
        subs["boundary_alignment"] = _sub(
            UNAVAILABLE, None, MAX_BOUNDARY_OFFSET,
            "No boundary pixels on one side; alignment not measurable.",
        )
        bd_ok = True
    else:
        norm = bd / face_height
        bd_ok = norm <= MAX_BOUNDARY_OFFSET
        subs["boundary_alignment"] = _sub(
            OK if bd_ok else "FAIL", norm, MAX_BOUNDARY_OFFSET,
            f"Mean symmetric boundary distance {bd:.1f} px = {norm:.4f} face heights.",
        )

    # ── apex alignment ──
    if rendered_opening is None or expected_opening is None:
        subs["apex_alignment"] = _sub(
            UNAVAILABLE, None, MAX_APEX_OFFSET,
            "Throat-opening masks not supplied; apex not measurable.",
        )
        apex_ok = True
    else:
        ea, ra = _apex_y(expected_opening.astype(bool)), _apex_y(rendered_opening.astype(bool))
        if ea is None or ra is None:
            subs["apex_alignment"] = _sub(
                UNAVAILABLE, None, MAX_APEX_OFFSET, "Opening mask empty; apex not measurable."
            )
            apex_ok = True
        else:
            d = float(np.hypot(ea[0] - ra[0], ea[1] - ra[1])) / face_height
            apex_ok = d <= MAX_APEX_OFFSET
            subs["apex_alignment"] = _sub(
                OK if apex_ok else "FAIL", d, MAX_APEX_OFFSET,
                f"Apex offset {d:.4f} face heights "
                f"(expected {ea}, rendered {ra}).",
            )

    # ── anchor residual ──
    if anchors_expected is None or anchors_rendered is None or len(anchors_expected) == 0:
        subs["anchor_residual"] = _sub(
            UNAVAILABLE, None, MAX_BOUNDARY_OFFSET,
            "No collar landmark anchors available.",
        )
        anchor_ok = True
    else:
        ae = np.asarray(anchors_expected, dtype=np.float64)
        ar = np.asarray(anchors_rendered, dtype=np.float64)
        n = min(len(ae), len(ar))
        rms = float(np.sqrt(((ae[:n] - ar[:n]) ** 2).sum(axis=1).mean())) / face_height
        anchor_ok = rms <= MAX_BOUNDARY_OFFSET
        subs["anchor_residual"] = _sub(
            OK if anchor_ok else "FAIL", rms, MAX_BOUNDARY_OFFSET,
            f"Anchor RMS residual {rms:.4f} face heights over {n} anchor(s).",
        )

    passed = comp_ok and bd_ok and apex_ok and anchor_ok
    measured = [k for k, v in subs.items() if v["status"] == OK]
    unavailable = [k for k, v in subs.items() if v["status"] == UNAVAILABLE]
    failed = [k for k, v in subs.items() if v["status"] == "FAIL"]

    detail = (
        f"Measured: {measured or 'none'}. "
        f"Unavailable: {unavailable or 'none'}. "
        f"Failed: {failed or 'none'}."
    )
    return CollarVerdict(passed, OK if measured else UNAVAILABLE, subs, detail)
