"""Opt-in framing and CPU intake for the V13.3.37 school profile."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image

from school_id_face_guard import face_gate
from v13_3_26_delivery import framing_plan, render_passport


@dataclass(frozen=True)
class SchoolFrame:
    size: tuple[int, int] = (384, 480)
    dpi: int = 240
    headroom: float = .07
    chest: float = 1.16

    def __post_init__(self):
        if (len(self.size) != 2 or min(*self.size, self.dpi) <= 0
                or not .038 <= self.headroom <= .12 or not 0 < self.chest <= 2):
            raise ValueError("Invalid school framing settings")


def conditioning_size(size):
    """The locked Qwen portrait resize, including its 16-pixel rounding."""
    return tuple(max(64, 16 * round(edge * 512 / max(size) / 16)) for edge in size)


def inspect_face(detector, rgb):
    return detector.inspect(np.asarray(rgb)[..., ::-1].copy())


def source_geometry(rgb, detector, profile):
    planned_size = conditioning_size(rgb.size)
    original = inspect_face(detector, rgb)
    planned = inspect_face(detector, rgb.resize(planned_size, Image.Resampling.LANCZOS))
    original_reason = face_gate(original, output_height=profile.size[1])
    planned_reason = face_gate(planned, output_height=profile.size[1])
    reasons = {
        "original": original_reason,
        "conditioned": planned_reason,
    }
    if original_reason == "insufficient_face_resolution":
        status, action = "SOURCE_REJECTED", "Use an original photograph with a larger, sharp face in frame."
    elif original_reason:
        status, action = "SOURCE_REVIEW_REQUIRED", "Review face visibility and original geometry."
    elif planned_reason:
        status, action = ("SOURCE_REVIEW_REQUIRED",
                          "The planned resize cannot support this output profile. Review source framing or profile before generation.")
    else:
        status, action = "GEOMETRY_PASS", None
    return {"status": status, "action": action, "reasons": reasons,
            "original_size": rgb.size, "conditioning_size": planned_size,
            "original_face_height": float(original.box[3]) if original.status == "observed" and original.box is not None else None,
            "conditioned_face_height": float(planned.box[3]) if planned.status == "observed" and planned.box is not None else None,
            "required_face_height": profile.size[1] / 3}


def preflight(path, manifest, detector, profile):
    """Require hash-bound human source review and CPU geometry before dispatch."""
    from api.school_id_phase1 import reviewed_source_file

    reviewed_source_file(path, manifest)
    with Image.open(path) as image:
        return source_geometry(image.convert("RGB"), detector, profile)


def adaptive_plan(alpha, face, original_size, profile, *, context_reviewed, accessory_boxes=(),
                  reviewed_head_bottom=None):
    """Fit the head and upper chest. Lower hair is classified at the bottom boundary."""
    if not context_reviewed:
        return {"status": "review_required", "reasons": ["neck_shoulders_and_chest_review_required"]}
    reason = face_gate(face, output_height=profile.size[1])
    if reason:
        return {"status": "review_required", "reasons": [reason]}
    height, width = alpha.shape
    scale = min(original_size[0] / width, original_size[1] / height)
    eyes = face.landmarks[:2].mean(axis=0)
    if reviewed_head_bottom is not None and reviewed_head_bottom < float(face.landmarks[:, 1].max()):
        raise ValueError("Reviewed head boundary would exclude facial landmarks")
    result = framing_plan(alpha, eyes, float(face.box[3]), scale, size=profile.size,
                          headroom=profile.headroom, chest=profile.chest,
                          reviewed_head_bottom=reviewed_head_bottom)
    if result["status"] != "framing_pass":
        return result
    left, top, right, bottom = result["crop_box"]
    x, y, w, h = map(float, face.box)
    if not (left <= x and top <= y and right >= x + w and bottom > y + h):
        return {**result, "status": "review_required", "reasons": ["mandatory_face_region_outside_crop"]}
    cut = [name for name, (l, t, r, b) in accessory_boxes
           if l < right and r > left and t < bottom and b > top
           and not (left <= l and top <= t and right >= r and bottom >= b)]
    if cut:
        return {**result, "status": "review_required", "reasons": ["crop_splits_visible_accessory"], "split_accessories": cut}
    return {**result, "face_region": [x, y, x + w, y + h],
            "neck_and_shoulders": "visually_reviewed_in_raw",
            "upper_chest_region": [left, y + h, right, bottom],
            "peripheral_hair": "natural_bottom_crop_allowed"}


def save_preview(master, plan, background, profile, directory, filename):
    if plan["status"] != "framing_pass" or Path(filename).name != filename or not filename:
        raise ValueError("A qualified plan and original basename are required")
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / filename
    render_passport(master, plan["crop_box"], background, size=profile.size).save(
        path, dpi=(profile.dpi, profile.dpi))
    with Image.open(path) as result:
        if result.size != profile.size or any(abs(v - profile.dpi) >= .02 for v in result.info["dpi"]):
            raise ValueError("Export dimensions or DPI did not match school profile")
    return path
