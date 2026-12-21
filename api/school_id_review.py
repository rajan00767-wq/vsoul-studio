"""Checklist and explicit operator approval for a school-ID review job."""

import hashlib
import json
import shutil
import time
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


def record_uniform_review_candidate(store, job_id, path, original_filename, *, neck_review=None):
    """Expose a school uniform preview without publishing a delivery."""
    job = store.get_job(job_id) or {}
    if job.get("status") == "cancelled":
        return
    # Review photographs are private artifacts. Move any diagnostic from the
    # web mounted outputs tree into the qualification workspace before a
    # browser endpoint can read it.
    path = Path(path).resolve() if path is not None else None
    previous_path = path
    outputs = (Path(__file__).resolve().parents[1] / "outputs").resolve()
    private_root = Path(__file__).resolve().parents[1] / "scratch" / "uniform_qualification" / "review_candidates"
    private = bool(job.get("private_qualification"))
    metadata = job.get("metadata") or {}
    if isinstance(metadata, str):
        try: metadata = json.loads(metadata)
        except ValueError: metadata = {}
    private = private or bool(metadata)
    if path is not None and (path == outputs or outputs in path.parents) and path.is_file():
        private_root.mkdir(parents=True, exist_ok=True)
        destination = private_root / f"{job_id}{path.suffix.lower()}"
        shutil.copy2(path, destination)
        path = destination
        try:
            previous_path.unlink(missing_ok=True)
        except OSError:
            pass
    blocked = neck_review is not None and neck_review.get("status") == "REVIEW_REQUIRED"
    lighting_flags = (neck_review or {}).get("portrait_lighting", {}).get("flags", [])
    store.update_job(
        job_id, status="needs_review", stage="needs_review", progress=100,
        diagnostic_path=path.as_posix() if path is not None else "", output_path="", result_url="",
        original_filename=original_filename,
        message=("School uniform compositing requires review" if blocked
                 else "School uniform candidate requires photographic review"),
        school_id_operator_review=True,
        **({"neck_compositing_review": neck_review, "defects": list(lighting_flags)}
           if neck_review is not None and not blocked else {}),
        **({"neck_compositing_review": neck_review, "defects": [neck_review["reason"], *lighting_flags],
            "school_id_delivery_eligible": False} if blocked else {}),
    )
    if private:
        store.update_job(job_id, private_qualification=True, school_id_delivery_eligible=False)


def approve_reviewed_job(store, job_id, *, checklist, reviewed_sha256, operator_approval,
                         operator_identity=None):
    validate_checklist(checklist)
    if operator_approval is not True:
        raise ValueError("Explicit operator approval is required")
    if any(v["status"] not in {"pass", "accepted_with_note"} for v in checklist.values()):
        raise ValueError("The checklist contains unresolved findings")
    try:
        job = store.get_job(job_id, strict=True)
    except TypeError:  # lightweight test/store adapters may expose only get_job(id)
        job = store.get_job(job_id)
    if not job or job.get("status") not in {"needs_review", "qualification_review"}:
        raise ValueError("Expected a review-required job")
    if neck_compositing_blocked(job):
        raise ValueError("Resolve the neck compositing finding before approval")
    is_private_qualification = str(job.get("private_qualification", "")).lower() in {"true", "1"}
    if (str(job.get("school_id_delivery_eligible", "")).lower() in {"false", "0"}
            and not is_private_qualification):
        raise ValueError("This diagnostic is blocked from school-ID delivery")
    path = Path(job["diagnostic_path"])
    if not path.is_file() or hashlib.sha256(path.read_bytes()).hexdigest() != reviewed_sha256:
        raise ValueError("The candidate differs from the reviewed photograph")
    delivery = ({"result_url": f"/api/download/{job_id}"}
                if str(job.get("school_id_operator_review")).lower() in {"true", "1"}
                and str(job.get("private_qualification", "")).lower() not in {"true", "1"}
                else {})
    fields = dict(status="done", stage="done", progress=100, output_path=str(path),
                  school_id_review={"checklist": checklist, "candidate_sha256": reviewed_sha256,
                                    "operator_approved": True,
                                    "operator_identity": str(operator_identity or "operator"),
                                    "approved_at": time.time()},
                  message="School ID photograph approved by operator", **delivery)
    if getattr(store, "__name__", "") == "job_store":
        store.update_job(job_id, strict=True, **fields)
    else:  # lightweight test/store adapters may expose only update_job(id, **fields)
        store.update_job(job_id, **fields)


def neck_compositing_blocked(job):
    review = job.get("neck_compositing_review") or {}
    if isinstance(review, str):
        try:
            review = json.loads(review)
        except ValueError:
            return True
    return not isinstance(review, dict) or review.get("status") == "REVIEW_REQUIRED"
