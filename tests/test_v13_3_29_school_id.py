import sys
from pathlib import Path

import numpy as np
import pytest

from api.batch_delivery import approved_archive_key, approved_entries
from scripts.school_id_profile import SchoolIDProfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from school_id_delivery import correct_lighting, prepare_school_pose


def test_school_id_profile_is_bounded():
    assert (SchoolIDProfile().width, SchoolIDProfile().height) == (413, 531)
    with pytest.raises(ValueError):
        SchoolIDProfile(width=384, height=10000)
    with pytest.raises(ValueError):
        SchoolIDProfile(headroom=float("nan"))


def test_school_pose_needs_independent_frontal_evidence():
    rgb = np.full((96, 80, 3), 100, np.uint8)
    assert prepare_school_pose(rgb, independently_frontal=False, eye_roll=0)[1] == "review_required"
    frontal, status = prepare_school_pose(rgb, independently_frontal=True, eye_roll=1)
    assert frontal is rgb and status == "skip"
    rotated, status = prepare_school_pose(rgb, independently_frontal=True, eye_roll=4, shoulder_tilt=4)
    assert status == "rotate_expanded" and rotated.shape[0] > rgb.shape[0]
    assert prepare_school_pose(rgb, independently_frontal=True, eye_roll=4, shoulder_tilt=0)[1] == "review_required"


@pytest.mark.parametrize("level,direction", [(70, 1), (200, -1)])
def test_lighting_is_limited_and_preserves_clear_pixels(level, direction):
    rgb = np.full((40, 40, 3), level, np.uint8)
    alpha = np.zeros((40, 40), np.uint8)
    alpha[5:-5, 5:-5] = 255
    corrected, _ = correct_lighting(rgb, alpha)
    assert np.array_equal(corrected[alpha == 0], rgb[alpha == 0])
    assert 0 < direction * (int(corrected[20, 20, 0]) - level) <= 7


def test_batch_export_excludes_review_and_failed_jobs():
    jobs = {
        "approved": {"status": "done", "output_path": "ready.png", "original_filename": "Student.JPG"},
        "review": {"status": "needs_review", "output_path": "preview.png"},
        "failed": {"status": "failed", "output_path": "partial.png"},
    }
    entries = approved_entries(jobs, jobs.get)
    assert entries == [("Student.png", "ready.png")]
    jobs["approved"]["status"] = "needs_review"
    assert approved_archive_key(entries) != approved_archive_key(approved_entries(jobs, jobs.get))
