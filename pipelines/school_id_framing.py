"""Deterministic school-ID crop using measured eyes and the existing alpha."""

import cv2
import numpy as np
from PIL import Image

from pipelines.v13_3_44_finishing import enforce_aspect_ratio
from scripts.school_id_profile import SchoolIDProfile


def plan_school_id_crop(
    foreground: Image.Image,
    size: tuple[int, int],
    headroom: float = SchoolIDProfile().headroom,
) -> dict:
    from pipelines.phase2_planner import get_admitted_face_app

    rgba = np.asarray(foreground.convert("RGBA"))
    height, width = rgba.shape[:2]
    target_width, target_height = size
    aspect = target_width / target_height
    faces = get_admitted_face_app().get(cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGR))
    if len(faces) != 1:
        return {"status": "face_geometry_unavailable", "crop_box": None}

    face = faces[0]
    _, labels = cv2.connectedComponents((rgba[..., 3] >= 128).astype(np.uint8))
    nose_x, nose_y = np.rint(face.kps[2]).astype(int)
    label = labels[np.clip(nose_y, 0, height - 1), np.clip(nose_x, 0, width - 1)]
    if label == 0:
        return {"status": "crown_geometry_unavailable", "crop_box": None}
    subject_y, subject_x = np.nonzero(labels == label)
    crown = int(subject_y.min())
    if crown == 0:
        return {"status": "crown_intersects_source_boundary", "crop_box": None, "crown_y": 0}

    eye_x, eye_y = face.kps[:2].mean(axis=0)
    # Place the eyes near 36% while keeping an upper-chest crop. Limit
    # the height by the original canvas so neither shoulder gets padded.
    desired_height = (eye_y - crown) / (0.36 - headroom)
    crop_height = min(round(desired_height), int(width / aspect),
                      int((height - crown) / (1 - headroom)))
    if crop_height < 2:
        return {"status": "crop_geometry_unavailable", "crop_box": None}
    crop_width = max(1, round(crop_height * aspect))
    # An intact top contour may receive headroom. Existing foreground at
    # the left and right edge is never extended with backdrop.
    left = int(np.clip(round(eye_x - crop_width / 2), 0, width - crop_width))
    top = round(crown - crop_height * headroom)
    box = enforce_aspect_ratio([left, top, left + crop_width, top + crop_height], size)
    head_band = subject_y <= nose_y
    if box[0] > subject_x[head_band].min() or box[2] <= subject_x[head_band].max():
        return {"status": "head_exceeds_requested_crop", "crop_box": None}

    return {
        "status": "framed",
        "crop_box": box,
        "crown_y": crown,
        "headroom": (crown - top) / crop_height,
        "eye_x_ratio": (float(eye_x) - left) / crop_width,
        "eye_y_ratio": (float(eye_y) - top) / crop_height,
        "chest_below_face_ratio": (box[3] - float(face.bbox[3])) / crop_height,
    }
