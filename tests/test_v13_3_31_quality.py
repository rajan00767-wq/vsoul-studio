import hashlib
from io import BytesIO
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from api import fashn_live_delivery as delivery
from api.school_id_review import CHECKS, approve_reviewed_job

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from school_id_shadow import lift_face_shadow


def test_shadow_lift_preserves_chroma_highlights_and_exterior():
    source = np.full((128, 128, 3), (186, 158, 141), dtype=np.uint8)
    source[40:82, 29:62] -= 80
    source[51, 44] = (255, 150, 140)
    out, metrics = lift_face_shadow(source, (32, 27, 63, 70), multiscale=True)
    delta = out.astype(np.int16) - source
    assert 0 < delta[53, 43, 0] <= 24
    assert np.array_equal(delta[..., 0], delta[..., 1])
    assert np.array_equal(delta[..., 1], delta[..., 2])
    assert not np.any(delta[0]) and not np.any(delta[51, 44])
    assert metrics["changed_pixels"]


def test_approval_requires_exact_candidate_and_resolved_checklist(tmp_path):
    photo = tmp_path / "candidate.png"
    photo.write_bytes(b"reviewed bytes")
    checksum = hashlib.sha256(photo.read_bytes()).hexdigest()
    job = {"status": "needs_review", "diagnostic_path": str(photo)}
    store = SimpleNamespace(get_job=lambda _: job, update_job=lambda _, **changes: job.update(changes))
    checklist = {name: {"status": "pass", "note": "Reviewed."} for name in CHECKS}
    with pytest.raises(ValueError, match="Explicit"):
        approve_reviewed_job(store, "job", checklist=checklist, reviewed_sha256=checksum, operator_approval=False)
    with pytest.raises(ValueError, match="differs"):
        approve_reviewed_job(store, "job", checklist=checklist, reviewed_sha256="0" * 64, operator_approval=True)
    checklist["lighting"]["status"] = "review_required"
    with pytest.raises(ValueError, match="unresolved"):
        approve_reviewed_job(store, "job", checklist=checklist, reviewed_sha256=checksum, operator_approval=True)
    checklist["lighting"]["status"] = "pass"
    approve_reviewed_job(store, "job", checklist=checklist, reviewed_sha256=checksum, operator_approval=True)
    assert job["status"] == "done" and job["output_path"] == str(photo)


def test_resident_error_retires_host_and_next_job_starts_clean(monkeypatch, tmp_path):
    class Host:
        def __init__(self, status):
            self.stdin = BytesIO()
            self.status = status
            self.waited = False

        def poll(self):
            return self.status

        def wait(self, timeout=None):
            self.waited = True

    first, second = Host(1), Host(None)
    hosts = iter((first, second))
    monkeypatch.setattr(delivery, "_resident", None)
    monkeypatch.setattr(delivery.subprocess, "Popen", lambda *a, **kw: next(hosts))
    failed = tmp_path / "failed"
    failed.with_suffix(".failure.json").write_text(json.dumps({"error": "invalid input"}))
    with pytest.raises(RuntimeError, match="invalid input"):
        delivery._dispatch_resident("host", tmp_path, failed, {})
    assert delivery._resident is None and first.waited and first.stdin.closed
    good = tmp_path / "good"
    good.mkdir()
    (good / "live_result.json").write_text('{"pid": 45}')
    assert delivery._dispatch_resident("host", tmp_path, good, {}) == {"pid": 45}
    delivery.close_resident()
    assert delivery._resident is None and second.waited and second.stdin.closed
