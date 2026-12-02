"""Phase 2A: Intelligent source assessment and processing planner (disabled by default)."""

from __future__ import annotations

import os
from typing import Any

import cv2
import numpy as np

from pipelines import v13_3_44_finishing as f44


def is_phase2_planner_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2_PLANNER_ENABLED", "0") == "1"


def assess_source_phase2(
    rgb_u8: np.ndarray,
    analysis: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Assess source portrait lighting, noise, completeness, and pose without inventing unsupported metrics."""
    h, w = rgb_u8.shape[:2]
    a = analysis or {}
    gate = f44.assess_input_quality_gate(rgb_u8, a)
    comp = f44.analyze_source_completeness(rgb_u8)

    roi = rgb_u8[int(h * 0.20):int(h * 0.50), int(w * 0.32):int(w * 0.68)]
    gray = cv2.cvtColor(roi, cv2.COLOR_RGB2GRAY)
    med = float(np.median(gray))
    p10, p95 = float(np.percentile(gray, 10)), float(np.percentile(gray, 95))
    hi_clip = float(np.mean(gray >= 245) * 100.0)
    lo_clip = float(np.mean(gray <= 20) * 100.0)
    noise_est = float(np.median(np.abs(cv2.Laplacian(gray, cv2.CV_32F))))

    tilt = a.get("tilt_angle_deg", "UNKNOWN")
    return {
        "gate": gate,
        "min_side_px": min(h, w),
        "face_luma_median": round(med, 2),
        "uneven_illumination_span": round(p95 - p10, 2),
        "hi_clip_pct": round(hi_clip, 2),
        "lo_clip_pct": round(lo_clip, 2),
        "noise_mad": round(noise_est, 2),
        "roll_deg": tilt,
        "yaw_pitch": "UNKNOWN",
        "gaze": "UNKNOWN",
        "clipped_crown": bool(comp.get("clipped_crown")),
    }


def plan_phase2_processing(assessment: dict[str, Any]) -> list[str]:
    """Determine required Phase 2 processing decisions from source assessment."""
    if not assessment["gate"]["allow_qwen"]:
        return ["REJECTED_INPUT"]

    decisions: list[str] = []
    tilt = assessment.get("roll_deg")
    if isinstance(tilt, (int, float)) and abs(float(tilt)) >= 3.0:
        decisions.append("ROLL_CORRECTION_REQUIRED")
    if assessment["face_luma_median"] < 115.0 or assessment["uneven_illumination_span"] > 110.0:
        decisions.append("LIGHTING_CORRECTION_REQUIRED")
    if assessment.get("clipped_crown"):
        decisions.append("LIMITED_RECONSTRUCTION_REQUIRED")
    if assessment["noise_mad"] > 12.0:
        decisions.append("MILD_NOISE_CORRECTION_REQUIRED")

    return decisions or ["STANDARD_PROCESSING"]
