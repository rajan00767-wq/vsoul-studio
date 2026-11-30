"""Source preflight and delivery face validation using the admitted face provider."""

import math


def face_gate(face, *, output_height):
    if face.status != "observed":
        return f"face_{face.status}"
    if face.count != 1:
        return "face_count_unqualified"
    if (face.box is None or len(face.box) != 4 or not all(math.isfinite(float(v)) for v in face.box)
            or min(face.box[2:]) <= 0):
        return "invalid_face_geometry"
    if float(face.box[3]) < output_height / 3:
        return "insufficient_face_resolution"
    return None
