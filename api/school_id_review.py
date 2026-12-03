"""Checklist and explicit operator approval for a school-ID review job."""

import hashlib
from pathlib import Path


CHECKS = (
    "identity", "uniform", "collar_placket", "original_clothing_leakage",
    "hair_accessories", "lighting", "camera_facing", "background", "framing", "source_resolution",
)
OUTCOMES = {"pass", "accepted_with_note", "review_required", "fail"}


def validate_checklist(checklist):
    if set(checklist) != set(CHECKS):
        raise ValueError("Provide a finding for every school-ID check")
    for name in CHECKS:
        finding = checklist[name]
        if finding["status"] not in OUTCOMES or not finding["note"].strip():
            raise ValueError(f"Invalid review finding: {name}")


def record_uniform_review_candidate(store, job_id, path, original_filename):
    """Expose a school uniform preview without publishing a delivery."""
    if (store.get_job(job_id) or {}).get("status") == "cancelled":
        return
    store.update_job(
        job_id, status="needs_review", stage="needs_review", progress=100,
        diagnostic_path=Path(path).as_posix(), output_path="", result_url="",
        original_filename=original_filename,
        message="School uniform candidate requires photographic review",
        school_id_operator_review=True,
    )


def approve_reviewed_job(store, job_id, *, checklist, reviewed_sha256, operator_approval):
    validate_checklist(checklist)
    if operator_approval is not True:
        raise ValueError("Explicit operator approval is required")
    if any(v["status"] not in {"pass", "accepted_with_note"} for v in checklist.values()):
        raise ValueError("The checklist contains unresolved findings")
    job = store.get_job(job_id)
    if not job or job.get("status") != "needs_review":
        raise ValueError("Expected a review-required job")
    if str(job.get("school_id_delivery_eligible", "")).lower() in {"false", "0"}:
        raise ValueError("This diagnostic is blocked from school-ID delivery")
    path = Path(job["diagnostic_path"])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != reviewed_sha256:
        raise ValueError("The candidate differs from the reviewed photograph")
    delivery = {"result_url": f"/api/download/{job_id}"} if str(job.get("school_id_operator_review")).lower() in {"true", "1"} else {}
    store.update_job(job_id, status="done", stage="done", progress=100, output_path=str(path),
                     school_id_review={"checklist": checklist, "candidate_sha256": reviewed_sha256,
                                       "operator_approved": True},
                     message="School ID photograph approved by operator", **delivery)
