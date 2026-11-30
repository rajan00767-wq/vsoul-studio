from pipelines.uniform_swap.experimental_pose_evidence import framing_evidence, iris_horizontal_fraction


def test_iris_uses_measured_eye_axis_and_abstains_without_pupil():
    assert iris_horizontal_fraction((6, 6), (0, 0), (10, 10)) == .6
    assert iris_horizontal_fraction(None, (0, 0), (10, 10)) is None
    assert iris_horizontal_fraction((6, 6), (0, 0), (0, 0)) is None


def test_framing_keeps_unknown_crown_separate_from_face_center():
    assert framing_evidence(800, 1000, (400, 500), None) == {
        "face_center_offset_xy": (0, 0), "headroom_fraction": None,
    }
