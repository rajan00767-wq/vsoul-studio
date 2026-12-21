"""Offline qualification only. Use model landmarks, never infer physical contact."""
import hashlib
from functools import lru_cache
from pathlib import Path
from threading import Lock

import cv2
import numpy as np

_ROOT = Path(__file__).resolve().parents[1] / "scratch/session67_mediapipe_models"
_LOCK = Lock()
_PINS = {
    "pose_landmarker_lite": "59929e1d1ee95287735ddd833b19cf4ac46d29bc7afddbbf6753c459690d574a",
    "hand_landmarker": "fbc2a30080c3c557093b5ddfc334698132eb341044ccee322ccf8bcf3607cde1",
}
UNKNOWN = "Manual review required. We could not verify the pose. Please face forward with shoulders visible and hands in your lap."


def _asset(name):
    data = (_ROOT / (name + ".task")).read_bytes()
    if hashlib.sha256(data).hexdigest() != _PINS[name]:
        raise ValueError("Unverified landmarker")
    return data


@lru_cache(maxsize=1)
def _models():
    from mediapipe.tasks.python import BaseOptions, vision

    def cpu(data):
        return BaseOptions(model_asset_buffer=data, delegate=BaseOptions.Delegate.CPU)

    pose, hand = map(_asset, _PINS)
    models = (
        vision.PoseLandmarker.create_from_options(vision.PoseLandmarkerOptions(
            base_options=cpu(pose), min_pose_presence_confidence=0.7)),
        vision.HandLandmarker.create_from_options(vision.HandLandmarkerOptions(
            base_options=cpu(hand), num_hands=2, min_hand_presence_confidence=0.8)),
    )

    return models


def close_models():
    with _LOCK:
        if _models.cache_info().currsize:
            for model in _models():
                model.close()
            _models.cache_clear()


def projected_crop(box, image_size, aspect):
    """Source-space estimate only. Final crown and matte are unavailable at intake."""
    from pipelines.qwen_studio_background import _CROP_TOP_MARGIN, _CROP_BOTTOM_MARGIN

    w, h = image_size
    x, y, right, chin = map(float, box)
    height = chin - y
    top = max(0., y - _CROP_TOP_MARGIN * height)
    bottom = min(h, chin + _CROP_BOTTOM_MARGIN * height)
    width = min(w, (bottom - top) * aspect)
    if not np.isfinite([*box, aspect]).all() or width <= 0 or bottom <= top:
        raise ValueError("Invalid crop geometry")
    left = min(max(0., (x + right - width) / 2), w - width)
    return left, top, left + width, bottom


def classify(box, hands, pose, world, *, crop=None):
    """Face-relative keypoints in source pixels. Body-only findings require review."""
    x, y, right, chin = box
    width, height = right - x, chin - y
    if min(width, height) <= 0 or not np.isfinite(box).all():
        return "REVIEW_REQUIRED", UNKNOWN
    def visible(i):
        return len(pose) > i and pose[i][2] >= .8

    # Never let an uncertain first hand mask a confirmed second hand.
    review = ""
    # An elevated elbow can remain visible when the wrist leaves the frame.
    # Use the existing confidence floor and never reject on arm geometry alone.
    raised = any(
        visible(shoulder) and visible(joint) and pose[joint][1] < pose[shoulder][1]
        for shoulder, elbow, wrist in ((11, 13, 15), (12, 14, 16))
        for joint in (elbow, wrist)
    )
    for hand in hands:
        if hand.shape != (21, 2) or not np.isfinite(hand).all():
            return "REVIEW_REQUIRED", UNKNOWN
        dx = np.abs((hand[:, 0] - (x + right) / 2) / width)
        dy = (hand[:, 1] - y) / height
        # Several distinct joints must overlap the head or immediate chin area.
        if np.count_nonzero((dx <= .65) & (dy >= -.35) & (dy <= 1.18)) >= 3:
            area = "chin" if np.median(dy) >= .85 else "face or hair"
            return "REJECTED", f"A raised hand is near your {area}. Please lower both hands into your lap and retake the photo."
        if np.any((dx <= 1.1) & (dy <= 1.45) & (dy >= -.6)):
            review = "Manual review required for a possible hand near your hair or neck. Retake with both hands lowered."
        elif crop is not None and not review:
            x0, y0, x1, y1 = crop
            hx, hy = hand.T
            if np.any((hx >= x0) & (hx < x1) & (hy >= y0) & (hy < y1)):
                review = "Manual review required. A hand may appear in the ID photo. Lower both hands below your chest and retake."
    if raised:
        return "REVIEW_REQUIRED", "Manual review required for a possible raised arm. Lower both arms, keep hands in your lap and retake the photo."
    if review:
        return "REVIEW_REQUIRED", review

    if not pose or not all(visible(i) for i in (11, 12)):
        return "REVIEW_REQUIRED", UNKNOWN
    left, other = pose[11][:2], pose[12][:2]
    for elbow, wrist in ((13, 15), (14, 16)):
        if not visible(wrist):
            continue
        start = pose[elbow][:2] if visible(elbow) else pose[wrist][:2]
        # Project the visible forearm onto the neck and shoulder region.
        rect = (int(min(left[0], other[0])), int(y - height / 2),
                max(1, int(abs(left[0] - other[0]))),
                max(1, int(max(left[1], other[1]) - y + height / 2)))
        if cv2.clipLine(rect, tuple(map(int, start)), tuple(map(int, pose[wrist][:2])))[0]:
            return "REVIEW_REQUIRED", "Manual review required for a possible raised arm. Retake with your arms down and neck and shoulders clear."
    if world is None:
        return "REVIEW_REQUIRED", UNKNOWN
    span = world[11] - world[12]
    if abs(span[2]) > abs(span[0]):
        return "REVIEW_REQUIRED", "Manual review required for possible body rotation. Turn both shoulders toward the camera and retake."
    if visible(23) and visible(24):
        torso = world[[23, 24]].mean(axis=0) - world[[11, 12]].mean(axis=0)
        if np.hypot(torso[0], torso[2]) > torso[1]:
            return "REVIEW_REQUIRED", "Manual review required for a possible reclining pose. Sit or stand upright and retake."
    return "ACCEPT", ""


def assess(rgb, box, *, aspect=600 / 800):
    try:
        if box is None:
            from pipelines.phase2_planner import get_dense_face_landmarks
            face = get_dense_face_landmarks(rgb)
            if face is None:
                return "REVIEW_REQUIRED", UNKNOWN
            box = (*face.min(axis=0), *face.max(axis=0))
        import mediapipe as mp
        h, w = rgb.shape[:2]
        if max(h, w) > 1024:
            scale = 1024 / max(h, w)
            rgb = cv2.resize(rgb, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(rgb))
        with _LOCK:
            body, fingers = _models()
            result = body.detect(image)
            hands = fingers.detect(image).hand_landmarks
        points = [np.array([(p.x*w, p.y*h) for p in hand]) for hand in hands]
        pose, world = [], None
        if result.pose_landmarks:
            pose = [(p.x*w, p.y*h, min(p.visibility, p.presence))
                    for p in result.pose_landmarks[0]]
            world = np.array([(p.x, p.y, p.z) for p in result.pose_world_landmarks[0]])
            if not np.isfinite(pose).all() or not np.isfinite(world).all():
                return "REVIEW_REQUIRED", UNKNOWN
        return classify(box, points, pose, world, crop=projected_crop(box, (w, h), aspect))
    except Exception:
        return "REVIEW_REQUIRED", UNKNOWN
