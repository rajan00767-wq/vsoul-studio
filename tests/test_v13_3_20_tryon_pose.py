import cv2
import numpy as np
from PIL import Image

from pipelines.uniform_swap.experimental_tryon_pose import Pose, choose_route, rotate_portrait, run_adaptive_tryon


def test_roll_correction_has_correct_sign():
    rgb = np.zeros((100, 100, 3), np.uint8)
    cv2.line(rgb, (10, 40), (90, 54), (255,255,255), 1)
    points = np.argwhere(np.asarray(rotate_portrait(Image.fromarray(rgb), np.degrees(np.arctan2(14,80))))[...,0] > 100)
    assert np.ptp(points[:,0]) <= 2


def test_pitch_requires_review_and_missing_gaze_does_not_pass_final_gate():
    assert choose_route(Pose(1, 7, 0, None, None, None)) == "review"
    image = Image.new("RGB", (10, 10))
    final, diagnostics = run_adaptive_tryon(
        image, lambda _: Pose(0,0,0,None,None,None), lambda *_: True,
        lambda value: value, lambda _: True, lambda _: None,
    )
    assert final is None
    assert not diagnostics["accepted"]
