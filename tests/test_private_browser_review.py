import hashlib
import shutil
import zipfile
from pathlib import Path
from uuid import uuid4

import pytest
from fastapi import HTTPException

from api import private_operator
from api.private_review import (Approval, PrivateZip, Rejection, ZipItem, approve_private,
    download_approved_private, private_approved_zip, private_job_status,
    private_preview, reject_private)


def invoke(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError("Route unexpectedly suspended on external I/O")


@pytest.fixture
def private_api(monkeypatch):
    root = Path.cwd() / "tests" / ".private_browser_review_tmp"
    shutil.rmtree(root, ignore_errors=True)
    root.mkdir(parents=True)
    monkeypatch.setattr(private_operator, "_ROOT", root)
    monkeypatch.setattr(private_operator, "_GRANTS", root / "scratch" / "uniform_qualification" / "operator_grants")
    jobs = {}
    def get_job(job_id, *, strict=False): return jobs.get(job_id)
    def update_job(job_id, **fields): jobs.setdefault(job_id, {}).update(fields)
    import job_store
    monkeypatch.setattr(job_store, "get_job", get_job)
    monkeypatch.setattr(job_store, "update_job", update_job)
    yield root, jobs
    shutil.rmtree(root, ignore_errors=True)


def add_job(private_api, filename="Student.png", contents=b"private candidate"):
    root, jobs = private_api
    job_id = str(uuid4())
    job_dir = root / "scratch" / "uniform_qualification" / job_id
    job_dir.mkdir(parents=True)
    candidate = job_dir / "preview.png"
    candidate.write_bytes(contents)
    uploads = root / "uploads"
    uploads.mkdir(exist_ok=True)
    source = uploads / f"{job_id}_source.png"
    source.write_bytes(b"private source")
    jobs[job_id] = {"job_id": job_id, "status": "needs_review", "stage": "needs_review", "progress": 100,
        "message": "Ready", "input_path": str(source), "diagnostic_path": str(candidate), "output_path": "",
        "original_filename": filename, "private_qualification": True, "school_id_operator_review": True,
        "school_id_delivery_eligible": False,
        "metadata": {"type": "qwen_uniform_internal_qualification", "original_filename": filename},
        "defects": ["Inspect fine hair edge"]}
    return job_id, candidate


def grant(job_id, scope="view", ttl=1800):
    return private_operator.issue_grant(job_id, (scope,), operator="Test Operator", ttl_seconds=ttl)


def checklist(status="pass"):
    from api.school_id_review import CHECKS
    return {name: {"status": status, "note": "Visually inspected"} for name in CHECKS}


def test_preview_requires_job_bound_view_authority_and_rejects_traversal(private_api):
    _, _ = private_api
    job_id, _ = add_job(private_api)
    token = grant(job_id, "view")
    with pytest.raises(HTTPException) as exc: invoke(private_preview(job_id, None))
    assert exc.value.status_code == 403
    assert str(invoke(private_preview(job_id, token)).path).endswith("preview.png")
    with pytest.raises(HTTPException) as exc: invoke(private_preview(str(uuid4()), token))
    assert exc.value.status_code == 403
    with pytest.raises(HTTPException) as exc: invoke(private_preview("../../windows/win.ini", token))
    assert exc.value.status_code == 403
    with pytest.raises(HTTPException) as exc:
        invoke(approve_private(job_id, Approval(checklist=checklist(), reviewed_sha256="0" * 64, operator_approval=True), token))
    assert exc.value.status_code == 403  # view authority does not imply approval


def test_approval_is_checklist_and_exact_hash_bound_and_replay_rejected(private_api):
    _, jobs = private_api
    job_id, candidate = add_job(private_api)
    token = grant(job_id, "approve")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    body = Approval(checklist=checklist(), reviewed_sha256=digest, operator_approval=True)
    assert invoke(approve_private(job_id, body, token))["status"] == "approved_private"
    assert jobs[job_id]["status"] == "done" and not jobs[job_id].get("result_url")
    with pytest.raises(HTTPException) as exc: invoke(approve_private(job_id, body, token))
    assert exc.value.status_code == 403


def test_modified_hash_and_unresolved_finding_cannot_approve(private_api):
    _, jobs = private_api
    job_id, candidate = add_job(private_api)
    token = grant(job_id, "approve")
    reviewed = hashlib.sha256(candidate.read_bytes()).hexdigest()
    candidate.write_bytes(b"modified candidate")
    with pytest.raises(HTTPException) as exc:
        invoke(approve_private(job_id, Approval(checklist=checklist(), reviewed_sha256=reviewed, operator_approval=True), token))
    assert exc.value.status_code == 409 and jobs[job_id]["status"] == "needs_review"
    second, _ = add_job(private_api)
    with pytest.raises(HTTPException) as exc:
        invoke(approve_private(second, Approval(checklist=checklist("review_required"), reviewed_sha256="0" * 64, operator_approval=True), grant(second, "approve")))
    assert exc.value.status_code == 409 and jobs[second]["status"] == "needs_review"


def test_approval_requires_explicit_confirmation_and_complete_resolved_checklist(private_api):
    _, jobs = private_api
    job_id, candidate = add_job(private_api)
    token = grant(job_id, "approve")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    with pytest.raises(HTTPException) as exc:
        invoke(approve_private(job_id, Approval(checklist=checklist(), reviewed_sha256=digest,
                                                operator_approval=False), token))
    assert exc.value.status_code == 409 and jobs[job_id]["status"] == "needs_review"
    # The decision credential is one-shot; a fresh scoped grant is required.
    token = grant(job_id, "approve")
    invalid = checklist()
    invalid["identity"]["status"] = "review_required"
    with pytest.raises(HTTPException) as exc:
        invoke(approve_private(job_id, Approval(checklist=invalid, reviewed_sha256=digest,
                                                operator_approval=True), token))
    assert exc.value.status_code == 409 and jobs[job_id]["status"] == "needs_review"


def test_correctable_checklist_error_does_not_consume_approval_grant(private_api):
    _, jobs = private_api
    job_id, candidate = add_job(private_api)
    token = grant(job_id, "approve")
    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    invalid = checklist()
    invalid["identity"]["note"] = ""
    with pytest.raises(HTTPException) as exc:
        invoke(approve_private(job_id, Approval(checklist=invalid, reviewed_sha256=digest,
                                                operator_approval=True), token))
    assert exc.value.status_code == 422 and jobs[job_id]["status"] == "needs_review"
    assert invoke(approve_private(job_id, Approval(checklist=checklist(), reviewed_sha256=digest,
                                                   operator_approval=True), token))["status"] == "approved_private"


def test_rejection_requires_a_scoped_one_shot_grant(private_api):
    _, jobs = private_api
    job_id, _ = add_job(private_api)
    token = grant(job_id, "reject")
    assert invoke(reject_private(job_id, Rejection(reason="Accessory detail lost"), token))["status"] == "rejected"
    assert jobs[job_id]["status"] == "rejected"
    with pytest.raises(HTTPException) as exc: invoke(reject_private(job_id, Rejection(reason="Replay"), token))
    assert exc.value.status_code == 403


def test_approved_download_and_filename_collision_handling(private_api):
    root, jobs = private_api
    rows = []
    for n in range(2):
        job_id, candidate = add_job(private_api, "Student.jpeg", b"approved" + bytes([n]))
        invoke(approve_private(job_id, Approval(checklist=checklist("accepted_with_note"),
            reviewed_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(), operator_approval=True), grant(job_id, "approve")))
        token = grant(job_id, "download")
        assert Path(invoke(download_approved_private(job_id, token)).path) == candidate
        rows.append((job_id, jobs[job_id]["output_path"]))
    # The archive builder used by the private ZIP route preserves the original
    # basename and applies the established case-insensitive suffix policy.
    archive_path = root / "approved.zip"
    from api.batch_delivery import build_approved_archive
    entries = [("Student.png", rows[0][1]), ("Student_1.png", rows[1][1])]
    assert build_approved_archive(entries, archive_path) == (2, 0)
    with zipfile.ZipFile(archive_path) as archive:
        assert archive.namelist() == ["Student.png", "Student_1.png"]


def test_expired_credential_is_rejected(private_api):
    _, _ = private_api
    job_id, _ = add_job(private_api)
    token = grant(job_id, "view", ttl=60)
    record_path = private_operator._grant_path(job_id, "view")
    import json
    record = json.loads(record_path.read_text())
    record["expires_at"] = 0
    record_path.write_text(json.dumps(record))
    with pytest.raises(HTTPException) as exc: invoke(private_job_status(job_id, token))
    assert exc.value.status_code == 403


def test_rejected_pending_modified_and_cross_job_results_cannot_download(private_api):
    _, jobs = private_api
    rejected, _ = add_job(private_api)
    invoke(reject_private(rejected, Rejection(reason="Quality issue"), grant(rejected, "reject")))
    with pytest.raises(HTTPException) as exc:
        invoke(download_approved_private(rejected, grant(rejected, "download")))
    assert exc.value.status_code == 403

    pending, candidate = add_job(private_api)
    other, _ = add_job(private_api)
    with pytest.raises(HTTPException) as exc:
        invoke(download_approved_private(pending, grant(other, "download")))
    assert exc.value.status_code == 403

    digest = hashlib.sha256(candidate.read_bytes()).hexdigest()
    invoke(approve_private(pending, Approval(checklist=checklist(), reviewed_sha256=digest,
        operator_approval=True), grant(pending, "approve")))
    candidate.write_bytes(b"changed after approval")
    with pytest.raises(HTTPException) as exc:
        invoke(download_approved_private(pending, grant(pending, "download")))
    assert exc.value.status_code == 409


def test_synthetic_fixture_is_explicit_in_authoritative_status(private_api):
    _, jobs = private_api
    job_id, _ = add_job(private_api)
    jobs[job_id]["status"] = "done"
    jobs[job_id]["metadata"]["synthetic_fixture"] = True
    result = invoke(private_job_status(job_id, grant(job_id, "view")))
    assert result["synthetic_fixture"] is True
    assert result["status"] == "done"


def test_private_zip_contains_only_approved_hash_verified_results(private_api, monkeypatch):
    _, jobs = private_api
    first, first_candidate = add_job(private_api, "Student.jpeg", b"approved one")
    duplicate, duplicate_candidate = add_job(private_api, "Student.jpg", b"approved two")
    rejected, _ = add_job(private_api, "Rejected.png", b"rejected")
    pending, _ = add_job(private_api, "Pending.png", b"pending")
    for job_id, candidate in ((first, first_candidate), (duplicate, duplicate_candidate)):
        invoke(approve_private(job_id, Approval(checklist=checklist(),
            reviewed_sha256=hashlib.sha256(candidate.read_bytes()).hexdigest(),
            operator_approval=True), grant(job_id, "approve")))
    invoke(reject_private(rejected, Rejection(reason="Not suitable"), grant(rejected, "reject")))

    captured = {}
    class CaptureResponse:
        def __init__(self, content, **kwargs):
            captured["bytes"] = content.getvalue()
            captured.update(kwargs)
    monkeypatch.setattr("api.private_review.StreamingResponse", CaptureResponse)
    body = PrivateZip(items=[ZipItem(job_id=jid, authority=grant(jid, "download"))
        for jid in (first, duplicate, rejected, pending)])
    invoke(private_approved_zip(body))
    with zipfile.ZipFile(__import__("io").BytesIO(captured["bytes"])) as archive:
        assert archive.namelist() == ["Student.png", "Student_1.png"]
        assert archive.read("Student.png") == first_candidate.read_bytes()
        assert archive.read("Student_1.png") == duplicate_candidate.read_bytes()

    first_candidate.write_bytes(b"modified approved result")
    with pytest.raises(HTTPException) as exc:
        invoke(private_approved_zip(PrivateZip(items=[ZipItem(job_id=first, authority=grant(first, "download"))])))
    assert exc.value.status_code == 409


def test_temporary_redis_failure_is_not_reported_as_missing(private_api, monkeypatch):
    _, _ = private_api
    job_id, _ = add_job(private_api)
    token = grant(job_id, "view")
    import job_store
    def unavailable(*args, **kwargs):
        raise job_store.JobStoreUnavailable("Redis did not answer")
    monkeypatch.setattr(job_store, "get_job", unavailable)
    with pytest.raises(HTTPException) as exc: invoke(private_job_status(job_id, token))
    assert exc.value.status_code == 503
    assert "temporarily unavailable" in exc.value.detail


def test_private_browser_modules_are_bound_to_qualification_runtime():
    from pipelines.qwen_uniform_qualification import _APP_FILES

    assert {"api/private_operator.py", "api/private_review.py", "api/school_id_review.py",
            "api/commercial_release.py", "scripts/issue_private_operator_grant.py"} <= _APP_FILES
