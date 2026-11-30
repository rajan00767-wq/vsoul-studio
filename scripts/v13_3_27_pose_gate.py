"""Keep out-of-plane pose edits in review until independent checks pass."""

from v13_3_25_pose import apply_inplane_correction

CHECKS = frozenset({
    "pose_improved", "identity", "expression", "skin_tone", "hair", "accessories",
    "original_clothing", "neck_shoulders",
})


def prepare_for_fashn(rgb, route, *, eye_roll=None, shoulder_tilt=None, pose_editor=None,
                      runtime_admitted=False, input_qualified=False, independently_verify=None):
    if route == "skip":
        return rgb, "skip"
    if route == "rotate_expanded":
        corrected = apply_inplane_correction(rgb, route, eye_roll=eye_roll, shoulder_tilt=shoulder_tilt)
        return (corrected, "rotate_expanded") if corrected is not rgb else (None, "review_required")
    if (route != "pose_only_candidate" or runtime_admitted is not True or input_qualified is not True
            or pose_editor is None or independently_verify is None):
        return None, "review_required"
    candidate = pose_editor(rgb)
    if candidate is None:
        return None, "review_required"
    review = independently_verify(rgb, candidate)
    if not isinstance(review, dict) or any(review.get(name) is not True for name in CHECKS):
        return None, "review_required"
    return candidate, "validated_pose_only"
