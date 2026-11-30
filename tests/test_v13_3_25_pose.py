from pathlib import Path
import sys

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v13_3_25_pose import PoseEstimate, apply_inplane_correction, camera_facing_route, correction_route, estimate_pose

# Authored synthetic noncoplanar points. They do not represent calibrated human anatomy.
XYZ = np.array([[-31, -23, -3], [31, -23, -3], [0, 0, -20], [-25, 20, -2],
                [25, 20, -2], [0, 46, 7], [0, -37, 6], [-43, 0, 19]], dtype=float)
CAMERA = np.array([[800, 0, 300], [0, 800, 400], [0, 0, 1]], dtype=float)
DISTORTION = np.zeros(5)


def projected(angles):
    matrix = cv2.Rodrigues(np.array([0, 0, np.radians(angles[2])]))[0] @ (
        cv2.Rodrigues(np.array([0, np.radians(angles[1]), 0]))[0]
        @ cv2.Rodrigues(np.array([np.radians(angles[0]), 0, 0]))[0])
    rotation = cv2.Rodrigues(matrix)[0]
    return cv2.projectPoints(XYZ, rotation, np.array([0., 0., 500.]), CAMERA, DISTORTION)[0].reshape(-1, 2)


@pytest.mark.parametrize("angles", [(0, 0, 0), (0, 25, 0), (-15, 0, 0), (0, 0, 10), (12, -18, 9)])
def test_known_synthetic_angles(angles):
    result = estimate_pose(XYZ, projected(angles), np.ones(8), CAMERA, DISTORTION, minimum_confidence=.5)
    np.testing.assert_allclose([result.pitch_deg, result.yaw_deg, result.roll_deg], angles, atol=1e-4)
    assert result.reprojection_rmse_px < 1e-6


def test_abstention_and_frontality_routing():
    xy = projected((0, 0, 0))
    confidence = np.ones(8)
    confidence[:3] = .1
    assert estimate_pose(XYZ, xy, confidence, CAMERA, DISTORTION, minimum_confidence=.5) is None
    result = estimate_pose(XYZ, xy, np.ones(8), CAMERA, DISTORTION, minimum_confidence=.5)
    controls = dict(angle_limits=[5, 5, 5], maximum_reprojection_rmse_px=1, angle_uncertainty_deg=[1, 1, 1])
    assert camera_facing_route(result, independently_calibrated=False, **controls) == "review_required"
    assert camera_facing_route(result, independently_calibrated=True, **controls) == "skip"
    controls["angle_uncertainty_deg"] = [1, 6, 1]
    assert camera_facing_route(result, independently_calibrated=True, **controls) == "review_required"


def test_correction_routes_and_expanded_rotation():
    options = dict(calibrated=True, uncertainty=[.2, .2, .2], frontal_limits=[3, 3, 2],
                   maximum_rmse=1, moderate_limits=[18, 18])
    assert correction_route(PoseEstimate(0, 0, 0, .2, 8), **options) == "skip"
    lean = PoseEstimate(0, 0, 4, .2, 8)
    assert correction_route(lean, eye_roll=4, shoulder_tilt=3, **options) == "rotate_expanded"
    assert correction_route(lean, eye_roll=4, shoulder_tilt=-3, **options) == "review_required"
    assert correction_route(PoseEstimate(8, 0, 0, .2, 8), **options) == "pose_only_candidate"
    assert correction_route(PoseEstimate(25, 0, 0, .2, 8), **options) == "review_required"
    rgb = np.zeros((100, 100, 3), dtype=np.uint8)
    assert apply_inplane_correction(rgb, "pose_only_candidate") is rgb
    assert apply_inplane_correction(rgb, "rotate_expanded", eye_roll=4, shoulder_tilt=3).shape[0] > 100
