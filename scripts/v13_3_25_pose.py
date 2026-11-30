"""Geometry-only pose diagnostics. The caller supplies calibrated correspondences."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class PoseEstimate:
    pitch_deg: float
    yaw_deg: float
    roll_deg: float
    reprojection_rmse_px: float
    supported_points: int


def estimate_pose(reference_xyz, observations_xy, confidence, camera_matrix, distortion,
                  *, minimum_confidence):
    """Report a fitted camera pose or abstain on inadequate geometry."""
    points = np.asarray(reference_xyz, dtype=np.float64)
    image = np.asarray(observations_xy, dtype=np.float64)
    scores = np.asarray(confidence, dtype=np.float64)
    camera = np.asarray(camera_matrix, dtype=np.float64)
    distortion = np.asarray(distortion, dtype=np.float64)
    if (points.ndim != 2 or points.shape[1] != 3 or image.shape != (len(points), 2)
            or scores.shape != (len(points),) or camera.shape != (3, 3)
            or not np.isfinite(camera).all() or not np.isfinite(distortion).all()
            or camera[0, 0] <= 0 or camera[1, 1] <= 0):
        raise ValueError("Malformed landmark correspondences or camera calibration")
    supported = ((scores >= minimum_confidence) & np.isfinite(scores)
                 & np.isfinite(points).all(axis=1) & np.isfinite(image).all(axis=1))
    points, image = points[supported], image[supported]
    if (len(points) < 6 or np.linalg.matrix_rank(points - points.mean(axis=0)) < 3
            or np.linalg.matrix_rank(image - image.mean(axis=0)) < 2):
        return None
    solved, rotation, translation = cv2.solvePnP(
        points, image, camera, distortion, flags=cv2.SOLVEPNP_SQPNP)
    if not solved:
        return None
    rotation, translation = cv2.solvePnPRefineLM(points, image, camera, distortion, rotation, translation)
    matrix, _ = cv2.Rodrigues(rotation)
    if np.any((points @ matrix.T + translation.T)[:, 2] <= 0):
        return None
    projected, _ = cv2.projectPoints(points, rotation, translation, camera, distortion)
    rmse = np.sqrt(np.mean(np.sum((projected.reshape(-1, 2) - image) ** 2, axis=1)))
    pitch, yaw, roll = cv2.RQDecomp3x3(matrix)[0]
    return PoseEstimate(float(pitch), float(yaw), float(roll), float(rmse), len(points))


def camera_facing_route(estimate, *, independently_calibrated, angle_limits,
                        maximum_reprojection_rmse_px, angle_uncertainty_deg):
    """Skip correction only when the full uncertainty interval is inside tolerance."""
    if estimate is None or not independently_calibrated:
        return "review_required"
    angles = np.abs([estimate.pitch_deg, estimate.yaw_deg, estimate.roll_deg])
    limits = np.asarray(angle_limits, dtype=np.float64)
    uncertainty = np.asarray(angle_uncertainty_deg, dtype=np.float64)
    if (limits.shape != (3,) or uncertainty.shape != (3,) or not np.isfinite(limits).all()
            or not np.isfinite(uncertainty).all() or np.any(limits <= 0) or np.any(uncertainty < 0)
            or not np.isfinite(maximum_reprojection_rmse_px) or maximum_reprojection_rmse_px < 0
            or estimate.reprojection_rmse_px > maximum_reprojection_rmse_px):
        return "review_required"
    return "skip" if np.all(angles + uncertainty <= limits) else "review_required"


def correction_route(estimate, *, calibrated, uncertainty, frontal_limits, maximum_rmse,
                     eye_roll=None, shoulder_tilt=None, moderate_limits=None):
    """Classify proposed actions. A pose-only candidate still requires admission."""
    if estimate is None or not calibrated:
        return "review_required"
    common = dict(independently_calibrated=True, maximum_reprojection_rmse_px=maximum_rmse,
                  angle_uncertainty_deg=uncertainty)
    if camera_facing_route(estimate, angle_limits=frontal_limits, **common) == "skip":
        return "skip"
    if (not np.isfinite(maximum_rmse) or maximum_rmse < 0
            or not np.isfinite(estimate.reprojection_rmse_px) or estimate.reprojection_rmse_px > maximum_rmse
            or len(uncertainty) != 3 or len(frontal_limits) != 3):
        return "review_required"
    errors = np.asarray(uncertainty)
    if not np.isfinite(errors).all() or np.any(errors < 0):
        return "review_required"
    pitch_yaw = np.abs([estimate.pitch_deg, estimate.yaw_deg])
    if (eye_roll is not None and shoulder_tilt is not None and np.all(pitch_yaw + errors[:2] <= frontal_limits[:2])
            and 2 <= abs(eye_roll) <= 6 and abs(eye_roll - shoulder_tilt) <= 2
            and abs(eye_roll - estimate.roll_deg) <= 2):
        return "rotate_expanded"
    if (moderate_limits is not None and any(pitch_yaw - errors[:2] > frontal_limits[:2])
            and np.all(pitch_yaw + errors[:2] <= moderate_limits)
            and abs(estimate.roll_deg) + errors[2] <= frontal_limits[2]):
        return "pose_only_candidate"
    return "review_required"


def apply_inplane_correction(rgb, route, *, eye_roll=None, shoulder_tilt=None):
    """Apply the admitted expanded-canvas roll transform for route B only."""
    if route != "rotate_expanded":
        return rgb
    from v13_3_23_geometry import correct_roll

    return correct_roll(rgb, eye_roll, shoulder_degrees=shoulder_tilt)
