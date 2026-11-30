import hashlib
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from commercial_model_admission import AdmissionError, Artifact
from v13_3_23_face import FACE_FILES, FaceProvider
from v13_3_23_geometry import assess, correct_roll, export_portrait
from v13_3_23_identity import score_pairs
from v13_3_23_minimal import restricted_access


def test_face_guard_refuses_missing_checkpoint_and_manifest_tampering(tmp_path):
    notice = b"diagnostic notice fixture"
    (tmp_path / "LICENSE").write_bytes(notice)
    entries = {
        name: Artifact(path, sha, "approved", license_id, "https://example.org/license", "LICENSE",
                       hashlib.sha256(notice).hexdigest())
        for name, (path, sha, _, license_id) in FACE_FILES.items()
    }
    with pytest.raises(AdmissionError, match="Required local file is missing"):
        FaceProvider(tmp_path, entries)
    (tmp_path / FACE_FILES["yunet"][0]).write_bytes(b"wrong bytes")
    with pytest.raises(AdmissionError, match="SHA-256 mismatch"):
        FaceProvider(tmp_path, entries)
    for event, args in [("import", ("fashn_human_parser",)), ("open", ("x/human-parser/model.safetensors",)),
                        ("socket.connect", ())]:
        with pytest.raises(RuntimeError):
            restricted_access(event, args)


def test_geometry_refuses_uncertain_roll_and_exports_300_dpi(tmp_path):
    points = [(85, 80), (115, 80), (100, 100), (90, 110), (110, 110)]
    geometry = assess((200, 240), np.asarray(points), shoulders=[(35, 180), (165, 180)], crown_y=30)
    assert geometry["roll_degrees"] == 0
    assert geometry["shoulder_tilt_degrees"] == 0
    assert geometry["headroom_fraction"] == 0.125
    assert geometry["eye_center_fraction"] == [0.5, 1 / 3]
    assert geometry["camera_facing_status"] == "review_required"
    rgb = np.full((240, 200, 3), (110, 120, 130), dtype=np.uint8)
    assert correct_roll(rgb, 4) is rgb
    assert correct_roll(rgb, 4, shoulder_degrees=4).shape[0] > 240
    alpha = np.zeros(rgb.shape[:2], dtype=np.float32)
    alpha[50:200, 60:140] = 1
    target = tmp_path / "out.png"
    result = export_portrait(rgb, alpha, points, (70, 58, 60, 72), target)
    with Image.open(target) as image:
        assert image.size == (413, 531)
        assert abs(image.info["dpi"][0] - 300) < 0.1
        assert image.getpixel((0, 0)) == (255, 255, 255)
    assert result["status"] == "review_required"
    with pytest.raises(ValueError, match="outside"):
        export_portrait(rgb, alpha, [(0, 0)] * 5, (0, 0, 60, 72), target)


def test_calibration_abstentions_and_split_integrity():
    def pair(name, split, identities):
        return dict(id=name, split=split, authorized=True,
                    left=dict(identity=identities[0], session="a", sha256=name + "a"),
                    right=dict(identity=identities[1], session="b", sha256=name + "b"))

    pairs = [pair("1", "calibration", ("student-a", "student-a")),
             pair("2", "holdout", ("student-b", "student-c"))]
    report = score_pairs(pairs, lambda a, b: (None, "no_face", "observed"))
    assert report["frozen_threshold"] is None
    assert report["summary"]["calibration"]["genuine"]["abstentions"] == 1
    assert report["identity_acceptance"] == "unqualified"
    with pytest.raises(ValueError, match="crosses"):
        score_pairs(pairs + [pair("3", "holdout", ("student-a", "student-d"))], None)
