import hashlib
from types import SimpleNamespace

from api.batch_delivery import approved_entries
from api.school_id_review import CHECKS, approve_reviewed_job, record_uniform_review_candidate


def test_uniform_preview_stays_out_of_delivery_until_explicit_approval(tmp_path):
    candidate = tmp_path / "candidate.png"
    candidate.write_bytes(b"immutable reviewed candidate")
    job = {"status": "processing"}
    store = SimpleNamespace(get_job=lambda _: job, update_job=lambda _, **fields: job.update(fields))

    record_uniform_review_candidate(store, "job", candidate, "Student.jpeg")
    assert job["status"] == "needs_review"
    assert job["diagnostic_path"] == candidate.as_posix()
    assert not job["output_path"] and not job["result_url"]
    assert approved_entries(["job"], store.get_job) == []

    checklist = {name: {"status": "pass", "note": "Reviewed."} for name in CHECKS}
    approve_reviewed_job(
        store, "job", checklist=checklist,
        reviewed_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(), operator_approval=True,
    )
    assert job["result_url"] == "/api/download/job"
    assert approved_entries(["job"], store.get_job) == [("Student.png", str(candidate))]


def test_cancelled_uniform_does_not_publish_a_preview(tmp_path):
    job = {"status": "cancelled"}
    store = SimpleNamespace(get_job=lambda _: job, update_job=lambda _, **fields: job.update(fields))
    record_uniform_review_candidate(store, "job", tmp_path / "candidate.png", "Student.png")
    assert job == {"status": "cancelled"}
