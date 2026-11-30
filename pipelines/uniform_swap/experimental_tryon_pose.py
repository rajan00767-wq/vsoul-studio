"""Experimental pose routing for a garment stage; production callers are unchanged."""
from dataclasses import dataclass
import math

import cv2
import numpy as np
from PIL import Image


@dataclass(frozen=True)
class Pose:
    yaw: float | None
    pitch: float | None
    roll: float | None
    gaze: float | None
    shoulder_tilt: float | None
    body_yaw: float | None


def choose_route(pose):
    head = (pose.yaw, pose.pitch, pose.roll)
    if any(value is None or not math.isfinite(value) for value in head):
        return "review"
    for value, limit in ((pose.yaw, 5), (pose.pitch, 5), (pose.gaze, 20), (pose.body_yaw, 10)):
        if value is not None and (not math.isfinite(value) or abs(value) > limit):
            return "review"
    if pose.shoulder_tilt is not None:
        if not math.isfinite(pose.shoulder_tilt):
            return "review"
        if abs(pose.shoulder_tilt - pose.roll) > 8:
            return "review"
    if abs(pose.roll) <= 3:
        return "skip"
    return "rotate" if abs(pose.roll) <= 15 else "review"


def rotate_portrait(image, roll):
    """Correct measured image-space eye-line angle without clipping the original canvas."""
    rgb = np.asarray(image.convert("RGB"))
    height, width = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), roll, 1)
    corners = np.array([[0, 0], [width - 1, 0], [0, height - 1],
                        [width - 1, height - 1]], np.float64)
    warped = cv2.transform(corners[None], matrix)[0]
    lower, upper = np.floor(warped.min(axis=0)), np.ceil(warped.max(axis=0))
    matrix[:, 2] -= lower
    new_width, new_height = (upper - lower + 1).astype(int)
    background = tuple(float(value) for value in np.median(rgb[0], axis=0))
    rotated = cv2.warpAffine(rgb, matrix, (new_width, new_height),
                             flags=cv2.INTER_CUBIC, borderValue=background)
    return Image.fromarray(rotated)


def prepare_portrait(image, assess, identity_ok, *, validated_qwen_correction=None):
    """Apply only a verified correction, leaving failed attempts out of try-on."""
    before = assess(image)
    route = choose_route(before)
    if route == "skip":
        return image, before, route
    if route == "rotate":
        proposed = rotate_portrait(image, before.roll)
    elif validated_qwen_correction is not None:
        proposed = validated_qwen_correction(image, before)
        if proposed is None:
            return image, before, "review"
        route = "qwen"
    else:
        return image, before, "review"
    after = assess(proposed)
    if choose_route(after) != "skip" or not identity_ok(image, proposed):
        return image, before, "review"
    return proposed, after, route


def verify_tryon_pose(before, after):
    """Return dimensional drift and block delivery on missing mandatory observations."""
    limits = {"yaw": 3, "pitch": 3, "roll": 3, "gaze": 8, "shoulder_tilt": 5, "body_yaw": 5}
    delta = {}
    for name in limits:
        initial, final = getattr(before, name), getattr(after, name)
        delta[name] = None if initial is None or final is None else abs(final - initial)
    accepted = choose_route(after) == "skip" and all(
        value is not None and value <= limits[name] for name, value in delta.items()
    )
    return accepted, delta


def run_adaptive_tryon(image, assess, identity_ok, tryon, quality_ok, frame, *, validated_qwen_correction=None):
    """Keep production framing downstream of pose and source identity checks."""
    prepared, before, route = prepare_portrait(
        image, assess, identity_ok, validated_qwen_correction=validated_qwen_correction,
    )
    if route == "review":
        return None, {"route": route}
    raw = tryon(prepared)
    pose_ok, drift = verify_tryon_pose(before, assess(raw))
    accepted = pose_ok and identity_ok(image, raw) and quality_ok(raw)
    return (frame(raw) if accepted else None), {"route": route, "pose_drift": drift, "accepted": accepted}
