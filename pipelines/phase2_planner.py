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
    mid_x = roi.shape[1] // 2
    left_med = float(np.median(gray[:, :mid_x]))
    right_med = float(np.median(gray[:, mid_x:]))
    lr_imbalance = abs(left_med - right_med)
    return {
        "gate": gate,
        "min_side_px": min(h, w),
        "face_luma_median": round(med, 2),
        "uneven_illumination_span": round(p95 - p10, 2),
        "lr_imbalance": round(lr_imbalance, 2),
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


def execute_phase2_plan(
    rgb_u8: np.ndarray,
    plan: list[str],
    roll_deg: float = 0.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Execute planner-selected non-generative enhancement operations (zero Qwen calls)."""
    if "REJECTED_INPUT" in plan:
        return rgb_u8, {"executed": [], "qwen_calls": 0, "status": "REJECTED_INPUT"}
    if plan == ["STANDARD_PROCESSING"]:
        return rgb_u8, {"executed": [], "qwen_calls": 0, "status": "STANDARD_PROCESSING"}

    out = rgb_u8.copy()
    executed: list[str] = []
    if "ROLL_CORRECTION_REQUIRED" in plan and abs(roll_deg) >= 3.0:
        h, w = out.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), float(roll_deg), 1.0)
        out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)
        executed.append("roll_correction")
    if "MILD_NOISE_CORRECTION_REQUIRED" in plan:
        out = cv2.fastNlMeansDenoisingColored(out, None, 3, 3, 7, 21)
        executed.append("mild_denoise")
    if "LIGHTING_CORRECTION_REQUIRED" in plan:
        h, w = out.shape[:2]
        alpha = np.full((h, w), 65535, dtype=np.uint16)
        out, dpr_info = f44.enhance_foreground_dprnet_512(out, alpha)
        executed.append(f"dprnet:{dpr_info['status']}")

    return out, {"executed": executed, "qwen_calls": 0, "status": "ENHANCED"}


def is_phase2b_lighting_enabled() -> bool:
    return os.environ.get("VSOUL_PHASE2B_LIGHTING_ENABLED", "0") == "1"


def correct_localized_lighting(
    rgb_u8: np.ndarray,
    max_gain: float = 1.35,
    sigma: float = 15.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Bounded low-frequency Lab luminance balancing preserving original chroma and high-frequency texture."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    l_ch = lab[:, :, 0]
    l_blur = cv2.GaussianBlur(l_ch, (0, 0), sigmaX=sigma, sigmaY=sigma)
    target_l = np.clip(0.5 * l_blur + 0.5 * float(np.median(l_ch)), 40.0, 210.0)
    gain = np.clip(target_l / np.maximum(l_blur, 20.0), 0.85, max_gain)
    lab[:, :, 0] = np.clip(l_ch * gain, 0.0, 255.0)
    out_u8 = cv2.cvtColor(np.clip(np.round(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)
    return out_u8, {"qwen_calls": 0, "max_gain_applied": round(float(np.max(gain)), 3)}
