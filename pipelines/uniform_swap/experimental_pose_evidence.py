"""Experimental geometry evidence from supplied landmarks, without model inference."""
import math


def iris_horizontal_fraction(iris, left_corner, right_corner):
    """Return normalized projected iris position, separate from eye gaze in degrees."""
    if iris is None or left_corner is None or right_corner is None:
        return None
    coords = (*iris, *left_corner, *right_corner)
    if len(coords) != 6 or not all(math.isfinite(value) for value in coords):
        return None
    dx, dy = (right_corner[i]-left_corner[i] for i in range(2))
    span = dx*dx + dy*dy
    if span <= 0 or dx <= 0:
        return None
    position = ((iris[0]-left_corner[0])*dx + (iris[1]-left_corner[1])*dy)/span
    return position if 0 <= position <= 1 else None


def framing_evidence(width, height, face_center, crown_y):
    """Report centering and headroom only for measured source coordinates."""
    if width <= 0 or height <= 0:
        raise ValueError("Frame size must be positive")
    center = None
    if face_center is not None and 0 <= face_center[0] < width and 0 <= face_center[1] < height:
        center = (face_center[0]/width-.5, face_center[1]/height-.5)
    headroom = crown_y/height if crown_y is not None and 0 <= crown_y < height else None
    return {"face_center_offset_xy": center, "headroom_fraction": headroom}
