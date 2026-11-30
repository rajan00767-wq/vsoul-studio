import hashlib
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from api.school_id_review import CHECKS, approve_reviewed_job

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from school_id_face_guard import face_gate


@pytest.mark.parametrize(("status", "count", "box", "expected"), [
    ("no_face", 0, None, "face_no_face"),
    ("multiple_faces", 2, None, "face_multiple_faces"),
    ("observed", 2, (0, 0, 185, 205), "face_count_unqualified"),
    ("observed", 1, (0, 0, 0, 205), "invalid_face_geometry"),
    ("observed", 1, (0, 0, 150, 159), "insufficient_face_resolution"),
    ("observed", 1, (0, 0, 185, 205), None),
])
def test_face_guard(status, count, box, expected):
    face = SimpleNamespace(status=status, count=count, box=box)
    assert face_gate(face, output_height=480) == expected


@pytest.mark.parametrize("flag", [False, "False", "0"])
def test_rejected_diagnostic_cannot_be_approved(tmp_path, flag):
    path = tmp_path / "diagnostic.png"
    path.write_bytes(b"diagnostic content")
    job = {"status": "needs_review", "diagnostic_path": str(path), "school_id_delivery_eligible": flag}
    store = SimpleNamespace(get_job=lambda _: job)
    checklist = {key: {"status": "pass", "note": "Reviewed."} for key in CHECKS}
    with pytest.raises(ValueError, match="blocked"):
        approve_reviewed_job(store, "job", checklist=checklist,
                             reviewed_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                             operator_approval=True)
