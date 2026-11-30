"""Deterministic school-ID review processing using the admitted image stack."""

import math

import cv2
import numpy as np

from v13_3_26_delivery import normalized_alpha
from v13_3_27_pose_gate import prepare_for_fashn


def prepare_school_pose(rgb, *, independently_frontal, eye_roll=None, shoulder_tilt=None):
    if independently_frontal is not True or eye_roll is None or not math.isfinite(eye_roll):
        return None, "review_required"
    if abs(eye_roll) < 2:
        return prepare_for_fashn(rgb, "skip")
    if (shoulder_tilt is not None and math.isfinite(shoulder_tilt)
            and 2 <= abs(eye_roll) <= 6 and abs(eye_roll - shoulder_tilt) <= 2):
        return prepare_for_fashn(rgb, "rotate_expanded", eye_roll=eye_roll, shoulder_tilt=shoulder_tilt)
    return None, "review_required"


def correct_lighting(rgb, alpha):
    """Use small global luminance changes. Estimate white balance from neutral foreground."""
    opacity = normalized_alpha(alpha)
    if rgb.shape != (*opacity.shape, 3) or rgb.dtype != np.uint8:
        raise ValueError("Lighting requires aligned RGB and alpha")
    core = opacity >= .98
    if core.sum() < 100:
        return rgb.copy(), {"status": "insufficient_foreground"}
    y = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    low, median, high = np.percentile(y[core], [10, 50, 90])
    exposure = float(np.clip((128 - median) * .065, -5, 5))
    contrast = float(np.clip(1 + (85 - (high - low)) * .00045, .98, 1.035))
    neutral = core & (np.ptp(rgb, axis=2) <= 10) & (y > 70) & (y < 225)
    balance = np.zeros(3)
    if neutral.sum() >= max(100, core.sum() * .06):
        channels = np.median(rgb[neutral], axis=0)
        balance = np.clip((channels.mean() - channels) * .25, -2, 2)
    blur = cv2.GaussianBlur(y, (0, 0), .8)
    detail = np.clip(.065 * (y - blur), -1.5, 1.5) * core
    delta = exposure + (y - median) * (contrast - 1) + detail
    output = np.clip(np.rint(rgb + (delta[..., None] + balance) * opacity[..., None]), 0, 255).astype(np.uint8)
    return output, {"status": "applied", "luminance_offset": exposure, "contrast": contrast,
                    "neutral_rgb_offsets": balance.tolist()}
