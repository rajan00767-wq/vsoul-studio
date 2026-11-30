"""Deterministic portrait geometry and export for an already admitted route."""

import math


def line_angle(points):
    (x0, y0), (x1, y1) = sorted((float(x), float(y)) for x, y in points)
    if x1 <= x0:
        return None
    return math.degrees(math.atan2(y1 - y0, x1 - x0))


def assess(size, landmarks, *, shoulders=None, crown_y=None):
    width, height = size
    eyes = landmarks[:2]
    x = sum(float(point[0]) for point in eyes) / 2
    y = sum(float(point[1]) for point in eyes) / 2
    return {
        "eye_center_fraction": [x / width, y / height],
        "roll_degrees": line_angle(eyes),
        "shoulder_tilt_degrees": line_angle(shoulders) if shoulders is not None else None,
        "headroom_fraction": crown_y / height if crown_y is not None and 0 <= crown_y < y else None,
        "yaw": None, "pitch": None, "gaze": None, "torso_yaw": None,
        "camera_facing_status": "review_required",
    }


def correct_roll(rgb, degrees, *, shoulder_degrees=None):
    """Rotate only a small shared tilt and preserve the whole frame."""
    if degrees is None or shoulder_degrees is None or not 2 <= abs(degrees) <= 6 or abs(degrees - shoulder_degrees) > 2:
        return rgb
    import cv2

    height, width = rgb.shape[:2]
    matrix = cv2.getRotationMatrix2D((width / 2, height / 2), degrees, 1)
    a, b = abs(matrix[0, 0]), abs(matrix[0, 1])
    new_width, new_height = math.ceil(width * a + height * b), math.ceil(width * b + height * a)
    matrix[:, 2] += [(new_width - width) / 2, (new_height - height) / 2]
    return cv2.warpAffine(rgb, matrix, (new_width, new_height), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def export_portrait(rgb, alpha, landmarks, box, output, *, size_mm=(35, 45), background=(255, 255, 255),
                    allow_top_padding=False):
    import numpy as np
    from PIL import Image

    width_mm, height_mm = size_mm
    if not all(math.isfinite(mm) and 10 <= mm <= 150 for mm in size_mm):
        raise ValueError("Physical dimensions must be between 10 and 150 mm")
    if len(background) != 3 or any(not 0 <= channel <= 255 for channel in background):
        raise ValueError("Invalid RGB background")
    if alpha.shape != rgb.shape[:2] or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
        raise ValueError("Invalid or unregistered matte")
    if not np.any(alpha >= .9) or np.all(alpha >= .9):
        raise ValueError("Foreground and background could not be established")
    height, width = rgb.shape[:2]
    eye_xy = np.asarray(landmarks[:2]).mean(axis=0)
    face_h = float(box[3])
    crop_h = round(face_h / .50)
    crop_w = round(crop_h * width_mm / height_mm)
    left = round(float(eye_xy[0]) - crop_w / 2)
    top = round(float(eye_xy[1]) - .40 * crop_h)
    padding = 0
    if allow_top_padding and top < 0 and 0 < crop_w <= width:
        padding = -top
        if padding > .12 * crop_h or np.any(alpha[0] >= .5):
            raise ValueError("Cannot add headroom to a clipped or tightly framed foreground")
        left = min(max(left, 0), width - crop_w)
    if min(crop_w, crop_h) < 1 or left < 0 or top < -padding or left + crop_w > width or top + crop_h > height:
        raise ValueError("Requested crop falls outside the registered portrait")
    # Preserve source tone. This experimental default applies no exposure change.
    w = alpha[..., None]
    composite = np.rint(rgb * w + np.asarray(background) * (1 - w)).astype(np.uint8)
    dimensions = tuple(round(mm * 300 / 25.4) for mm in size_mm)
    image = Image.fromarray(composite)
    if padding:
        canvas = Image.new("RGB", (width, height + padding), tuple(background))
        canvas.paste(image, (0, padding))
        image = canvas
    image = image.crop((left, top + padding, left + crop_w, top + crop_h + padding))
    image.resize(dimensions, Image.Resampling.LANCZOS).save(output, dpi=(300, 300))
    report = {"crop_box": [left, top, left + crop_w, top + crop_h], "pixel_size": dimensions,
              "dpi": 300, "status": "review_required"}
    if allow_top_padding:
        report["top_background_padding_pixels"] = padding
    return report
