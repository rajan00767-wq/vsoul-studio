"""Deterministic school-ID crop using measured eyes and the existing alpha."""

import cv2
import numpy as np
from PIL import Image

from pipelines.v13_3_44_finishing import enforce_aspect_ratio
from scripts.school_id_profile import SchoolIDProfile

# Clearance kept outside the widest protected point, as a fraction of the
# protected head width. A crop that merely touches the outermost hair pixel
# still shaves the matte's soft edge, so the solved crop is held off it.
HAIR_CLEARANCE = .02


def _preserve_enhance_frame(width, height, size, eye_x, eye_y, crown, head_min, head_max,
                            subject_x, subject_y, content_box):
    """Keep the largest undistorted in-frame crop around an already framed portrait."""
    from math import gcd
    target = .36
    if abs(eye_y / height - target) > .03:
        return None
    divisor = gcd(*size)
    dx, dy = size[0] // divisor, size[1] // divisor
    x0, y0, x1, y1 = 0, 0, width, height
    if content_box is not None:
        x0, y0 = max(0, int(np.ceil(content_box[0]))), max(0, int(np.ceil(content_box[1])))
        x1, y1 = min(width, int(content_box[2])), min(height, int(content_box[3]))
    # Bottom is constrained by the last real row. Never invent a strip of shirt.
    count = int(min((x1-x0)/dx, (eye_y-y0)/(target*dy), (y1-eye_y)/((1-target)*dy)) + 1e-6)
    cw, ch = count*dx, count*dy
    if ch < .95*height or cw < .94*width or count < 1:
        return None
    top = int(round(eye_y - target*ch))
    if top < y0 or top+ch > y1 or crown-top < .025*ch:
        return None
    clearance = max(1,round(HAIR_CLEARANCE*(head_max-head_min+1)))
    # Include detached-looking curls below the nose and both shoulder contours.
    band = subject_x[(subject_y >= top) & (subject_y < top+ch)]
    if not band.size:
        return None
    lo = max(x0,head_max+1+clearance-cw,int(band.max())+1-cw)
    hi = min(x1-cw,head_min-clearance,int(band.min()))
    if lo > hi:
        return None
    left = int(np.clip(round(eye_x-cw/2),lo,hi))
    return [left,top,left+cw,top+ch]



def plan_school_id_crop(
    foreground: Image.Image,
    size: tuple[int, int],
    headroom: float = SchoolIDProfile().headroom,
    content_box: tuple[float, float, float, float] | None = None,
    *, preserve_frame: bool = False,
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
    # Everything at or above the nose: skull, hair volume, ribbons, bows,
    # braids and ears. This band is protected -- the crop may never cut it.
    head_band = subject_y <= nose_y
    head_min, head_max = int(subject_x[head_band].min()), int(subject_x[head_band].max())
    head_width = head_max - head_min + 1

    # Preferred magnification: eyes near 36% of frame with the requested
    # headroom above the crown.
    desired_height = (eye_y - crown) / (0.36 - headroom)
    # A hairstyle wider than the preferred crop is not a reason to clip it.
    # Widen the crop instead, keeping the requested aspect, which lowers
    # subject magnification rather than stretching or cropping the hair.
    protected_width = head_width + 2 * max(1, round(HAIR_CLEARANCE * head_width))
    # +1 because the right edge is exclusive and must clear the last pixel.
    required_height = (protected_width + 1) / aspect
    # Session 50's aspect fix pads a non-matching source with a solid colour
    # band (Session 51's clamp then voids the ambiguous alpha in that band).
    # There is no real photograph past content_box, so the crop ceiling must
    # not reach into it. Measured on a square source with a wide hairstyle:
    # "widened_for_hairstyle" grew crop_height toward the full canvas height,
    # placing the crop's bottom edge one pixel short of the canvas edge and
    # deep inside the vertical padding band, which showed up as an abrupt
    # rectangular transparent notch cut into the garment's lower corners in
    # the final export. Bounding the ceiling by content_box's own edges keeps
    # every existing crop unaffected when there is no padding (content_box is
    # None, or already reaches the canvas edge).
    ceiling_width = width if content_box is None else min(width, content_box[2])
    ceiling_height = height if content_box is None else min(height, content_box[3])
    ceiling = min(int(ceiling_width / aspect), int((ceiling_height - crown) / (1 - headroom)))
    crop_height = min(max(round(desired_height), int(np.ceil(required_height))), ceiling)
    if crop_height < 2:
        return {"status": "crop_geometry_unavailable", "crop_box": None}
    crop_width = max(1, round(crop_height * aspect))

    # Centre on the protected head rather than the eyes once the hairstyle
    # drives the width: an asymmetric style would otherwise push one side out.
    centre = eye_x if crop_width >= head_width + 2 else (head_min + head_max) / 2
    left = int(np.clip(round(centre - crop_width / 2), 0, max(0, width - crop_width)))
    # Keep the protected band inside the crop where the canvas allows it.
    if left > head_min:
        left = max(0, head_min)
    if left + crop_width <= head_max:
        left = min(max(0, width - crop_width), head_max - crop_width + 1)
    top = round(crown - crop_height * headroom)
    box = enforce_aspect_ratio([left, top, left + crop_width, top + crop_height], size)
    preserved = None
    if preserve_frame:
        preserved = _preserve_enhance_frame(width, height, size, float(eye_x), float(eye_y),
                                             crown, head_min, head_max, subject_x, subject_y, content_box)
        if preserved is not None:
            box = preserved
            left, top = box[:2]
            crop_width, crop_height = box[2]-left, box[3]-top
    # The gate is unchanged. Adaptive sizing gives it a crop that can pass;
    # when no aspect-preserving crop fits the hairstyle, it still rejects.
    if box[0] > head_min or box[2] <= head_max:
        return {
            "status": "head_exceeds_requested_crop",
            "crop_box": None,
            "head_width": head_width,
            "protected_width": protected_width,
            "crop_width": crop_width,
            "canvas_width": width,
        }

    # Long hair reaching past the nose cannot be told from a dark garment by
    # geometry or luminance: on Q02 a "dark pixel" rule called 53% of the navy
    # waistcoat hair. The admitted face model supplies five landmarks and no
    # hair class, and no semantic parser is bound to this runtime, so the
    # planner reports contact with the canvas edge as evidence and leaves the
    # judgement to photographic review rather than inventing a hair mask.
    # Shoulders reach the canvas edge in every ordinary upper-chest portrait,
    # so edge contact alone says nothing. Only contact in the band between the
    # nose and the top of the shoulders can be hair; below that it is garment.
    # face.bbox[3] is the chin, and the shoulder line sits below it.
    chin = float(face.bbox[3])
    side_band = (subject_y > nose_y) & (subject_y < chin)
    touches_edge = bool(side_band.any() and (
        (subject_x[side_band] <= 0).any() or (subject_x[side_band] >= width - 1).any()
    ))

    return {
        "status": "framed",
        **({"preserved_frame": preserved is not None} if preserve_frame else {}),
        "crop_box": box,
        "crown_y": crown,
        "headroom": (crown - top) / crop_height,
        "eye_x_ratio": (float(eye_x) - left) / crop_width,
        "eye_y_ratio": (float(eye_y) - top) / crop_height,
        "chest_below_face_ratio": (box[3] - float(face.bbox[3])) / crop_height,
        "head_width": head_width,
        "hair_clearance_px": min(head_min - box[0], box[2] - 1 - head_max),
        "widened_for_hairstyle": crop_height > round(desired_height),
        # True means the subject already met the canvas edge below the nose,
        # so any crop inherits that contact. Not a framing fault, and not a
        # claim that the pixels are hair.
        "subject_meets_canvas_edge_below_nose": touches_edge,
        "below_nose_review_required": touches_edge,
    }
