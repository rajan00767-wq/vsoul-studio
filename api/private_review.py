"""Private, job-bound browser review for qualification photographs.

Every route requires a separately issued, expiring operator grant. No route
issues credentials and no public request can promote itself to operator.
"""
from __future__ import annotations

import asyncio
import hashlib
import io
import json
import time
import zipfile
from pathlib import Path

from fastapi import APIRouter, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

import job_store
from api import private_operator as authority
from api.school_id_review import CHECKS, approve_reviewed_job, neck_compositing_blocked, validate_checklist

router = APIRouter(prefix="/private", tags=["private-review"])


def _job(job_id: str) -> dict:
    try:
        authority._canonical_job(job_id)
        job = job_store.get_job(job_id, strict=True)
    except authority.OperatorAuthorityError as exc:
        raise HTTPException(400, str(exc)) from exc
    except job_store.JobStoreUnavailable as exc:
        raise HTTPException(503, "Private job status is temporarily unavailable; refresh safely") from exc
    if not job:
        raise HTTPException(404, "Private job not found")
    metadata = job.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            metadata = json.loads(metadata)
        except (TypeError, ValueError):
            metadata = {}
    if not (job.get("private_qualification") or metadata.get("type") == "qwen_uniform_internal_qualification"
            or job.get("school_id_operator_review")):
        raise HTTPException(404, "Private review job not found")
    return job


def _authorize(job_id: str, scope: str, token: str | None, *, once=False) -> dict:
    try:
        return (authority.consume_once if once else authority.authorize)(job_id, scope, token)
    except authority.OperatorAuthorityError as exc:
        raise HTTPException(403, str(exc)) from exc


def _candidate(job_id: str, job: dict) -> Path:
    try:
        return authority.private_candidate_path(job, job_id)
    except authority.OperatorAuthorityError as exc:
        raise HTTPException(404, str(exc)) from exc


def _source(job_id: str, job: dict) -> Path:
    path = Path(job.get("input_path") or "")
    if not path.is_absolute():
        path = authority._ROOT / path
    path = path.resolve()
    roots = [(authority._ROOT / "uploads").resolve(),
             (authority._ROOT / "scratch" / "uniform_qualification").resolve()]
    is_job_upload = path.parent == roots[0] and path.name.startswith(f"{job_id}_")
    is_job_qualification = path.parent == (roots[1] / job_id).resolve()
    is_pilot_upload = (path.parent == (roots[1] / job_id / "pilot_uploads").resolve()
                       and path.name.startswith(f"{job_id}_"))
    if not path.is_file() or not (is_job_upload or is_job_qualification or is_pilot_upload):
        raise HTTPException(404, "Private source photograph is unavailable")
    return path


def _summary(job_id: str, job: dict) -> dict:
    metadata = job.get("metadata") or {}
    if isinstance(metadata, str):
        try: metadata = json.loads(metadata)
        except ValueError: metadata = {}
    if not isinstance(metadata, dict):
        metadata = {}
    rejection = job.get("operator_rejection") or {}
    if isinstance(rejection, str):
        try: rejection = json.loads(rejection)
        except (TypeError, ValueError): rejection = {}
    if not isinstance(rejection, dict):
        rejection = {}
    findings = job.get("defects") or job.get("quality_findings") or []
    if isinstance(findings, str):
        try: findings = json.loads(findings)
        except (TypeError, ValueError): findings = [findings]
    if not isinstance(findings, list):
        findings = [findings] if findings else []
    return {
        "job_id": job_id, "status": job.get("status"), "stage": job.get("stage"),
        "progress": int(job.get("progress") or 0), "message": job.get("message") or "",
        "error": job.get("error_message") or "", "findings": findings,
        "compositing_blocked": neck_compositing_blocked(job),
        "original_filename": job.get("original_filename") or metadata.get("original_filename") or Path(job.get("input_path") or "photo.png").name,
        "review": job.get("school_id_review") or {},
        "operator_rejection": rejection,
        "synthetic_fixture": job.get("synthetic_fixture") is True or metadata.get("synthetic_fixture") is True,
    }


class Approval(BaseModel):
    checklist: dict
    reviewed_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    operator_approval: bool


class Rejection(BaseModel):
    reason: str = Field(min_length=3, max_length=2000)


class ZipItem(BaseModel):
    job_id: str
    authority: str


class PrivateZip(BaseModel):
    items: list[ZipItem] = Field(min_length=1, max_length=100)


def _prepare_original_upload(source_bytes, permit, auth):
    """Reproduce the reviewed direct input locally before allowing queue submission."""
    import numpy as np
    from PIL import Image
    from pipelines.adaptive_lighting import enhance
    from pipelines.phase2_planner import assess_eye_gaze_mediapipe, assess_pose_mediapipe, assess_source_phase2
    from pipelines.qwen_studio_background import normalize_qwen_background, separate_qwen_background
    from pipelines.uniform_encoder_inputs import fit_diffusion_portrait

    with Image.open(io.BytesIO(source_bytes)) as uploaded:
        if uploaded.format not in {"PNG", "JPEG"} or uploaded.width * uploaded.height > 24_000_000:
            raise ValueError("Unsupported original image")
        portrait = uploaded.convert("RGB")
    rgb = np.asarray(portrait)
    quality = assess_source_phase2(rgb)["gate"]
    pose = assess_pose_mediapipe(rgb)
    gaze = assess_eye_gaze_mediapipe(rgb)
    if (quality.get("disposition") != "ACCEPT"
            or gaze.get("gaze_class") != "CAMERA_GAZE_CANDIDATE"
            or any(not isinstance(pose.get(f"{axis}_deg"), (int, float))
                   or not abs(pose[f"{axis}_deg"]) <= limit
                   for axis, limit in (("yaw", 5), ("pitch", 5), ("roll", 2)))):
        raise ValueError("Original needs intake or pose review")
    lighting = enhance(rgb, workflow="uniform")
    if lighting.review_required or lighting.decision not in {"PRESERVE", "BOUNDED_EXPOSURE", "LOCALIZED_LIGHTING"}:
        raise ValueError("Original needs lighting review")
    accepted = Image.fromarray(lighting.rgb)
    background = tuple(map(int, permit.direct_studio_background.split(",")))
    guide = normalize_qwen_background(separate_qwen_background(accepted), background)
    encoded = io.BytesIO()
    guide.save(encoded, format="PNG")
    if hashlib.sha256(encoded.getvalue()).hexdigest() != auth["source_sha256"]:
        raise ValueError("Internally prepared input differs from the reviewed conditioning")
    canvas, _ = fit_diffusion_portrait(guide, (432, 576), background)
    return {
        "original_upload_sha256": hashlib.sha256(source_bytes).hexdigest(),
        "accepted_portrait_rgb_sha256": hashlib.sha256(accepted.tobytes()).hexdigest(),
        "prepared_generation_input_sha256": auth["source_sha256"],
        "generation_canvas_rgb_sha256": hashlib.sha256(canvas.tobytes()).hexdigest(),
        "uniform_reference_sha256": auth["reference_sha256"],
        "garment_detail_sha256": auth["garment_detail_sha256"],
    }


@router.post("/jobs/{job_id}/submit")
async def submit_private_qualification(
    job_id: str,
    person_file: UploadFile = File(...),
    uniform_file: UploadFile = File(...),
    background_rgb: str = Form(...),
    width: int = Form(...),
    height: int = Form(...),
    x_vsoul_operator: str | None = Header(default=None),
):
    """Submit one exact, pre-authorized photograph to the private worker.

    A separate one-shot execute grant is required in addition to the
    photographic inference permit already bound to this job and its hashes.
    This endpoint cannot mint or replace that permit.
    """
    if not job_store.health_check():
        raise HTTPException(503, "Private qualification queue is unavailable; no job was submitted")
    _authorize(job_id, "execute", x_vsoul_operator)
    try:
        authority._canonical_job(job_id)
        from pipelines.qwen_uniform_qualification import inspect_qualification
        permit = inspect_qualification(job_id)
    except Exception as exc:
        raise HTTPException(403, "No valid, unconsumed photographic execution permit for this job") from exc
    if (permit.directory / "consumed").exists():
        raise HTTPException(409, "The photographic inference permit was already consumed")
    source_bytes, reference_bytes = await person_file.read(), await uniform_file.read()
    if len(source_bytes) > 20 * 1024 * 1024 or len(reference_bytes) > 20 * 1024 * 1024:
        raise HTTPException(413, "Photographs must be 20 MB or smaller")
    auth = json.loads((permit.directory / "authorization.json").read_bytes())
    original_upload = auth.get("original_upload") is True
    expected_source = auth.get("original_portrait_sha256") if original_upload else hashlib.sha256(permit.source.read_bytes()).hexdigest()
    if hashlib.sha256(source_bytes).hexdigest() != expected_source:
        raise HTTPException(409, "Uploaded source does not match this job's photographic permit")
    if hashlib.sha256(reference_bytes).hexdigest() != hashlib.sha256(permit.reference.read_bytes()).hexdigest():
        raise HTTPException(409, "Selected uniform reference does not match this job's photographic permit")
    setup = auth.get("generation_setup") or {}
    required_bg = ",".join(str(v) for v in setup.get("background_rgb", []))
    final_size = setup.get("final_size") or []
    if (background_rgb.strip() != required_bg or final_size != [width, height]
            or setup.get("steps") != 4 or setup.get("cfg") != 1.0):
        raise HTTPException(409, "Requested background or output size differs from the admitted permit")
    try:
        existing = job_store.get_job(job_id, strict=True)
    except job_store.JobStoreUnavailable as exc:
        raise HTTPException(503, "Private job status is temporarily unavailable; no job was submitted") from exc
    if existing:
        raise HTTPException(409, "A job record already exists; submission is not repeatable")
    preparation = None
    if original_upload:
        if not permit.accessory_states or "UNKNOWN" in permit.accessory_states.values() or permit.garment_detail is None:
            raise HTTPException(409, "Original uploads require reviewed accessory states and garment detail")
        try:
            preparation = await asyncio.to_thread(_prepare_original_upload, source_bytes, permit, auth)
        except (KeyError, OSError, RuntimeError, ValueError) as exc:
            raise HTTPException(409, "Original upload preparation requires review") from exc
    original_name = Path(person_file.filename or "photograph.png").name
    try:
        _authorize(job_id, "execute", x_vsoul_operator, once=True)
        job_store.create_job(job_id, {
        "job_id": job_id, "status": "queued", "stage": "queued", "progress": 0,
        "message": "Private qualification queued",
        "input_path": str(permit.directory / "original_portrait.png" if original_upload else permit.source),
        "output_path": "", "result_url": "", "original_filename": original_name,
        "private_qualification": True,
        **({"preparation_hashes": preparation} if preparation is not None else {}),
        "metadata": {"type": "qwen_uniform_internal_qualification", "original_filename": original_name,
                     "uniform_path": str(permit.reference), "background_rgb": required_bg,
                     "width": width, "height": height, "steps": 4, "cfg": 1.0},
        "_ts": time.time(),
        }, strict=True)
        position = job_store.push_to_queue_priority(job_id, "high", strict=True)
    except job_store.JobStoreUnavailable as exc:
        raise HTTPException(503, "Private qualification queue became unavailable; refresh status before acting again") from exc
    return {"job_id": job_id, "status": "queued", "queue_position": position,
            "message": "Private job queued under its existing one-shot photographic permit"}


@router.get("/jobs/{job_id}")
async def private_job_status(job_id: str, x_vsoul_operator: str | None = Header(default=None)):
    _authorize(job_id, "view", x_vsoul_operator)
    job = _job(job_id)
    result = _summary(job_id, job)
    try:
        result["candidate_sha256"] = hashlib.sha256(_candidate(job_id, job).read_bytes()).hexdigest()
    except HTTPException:
        result["candidate_sha256"] = None
    return result


@router.get("/jobs/{job_id}/source")
async def private_source(job_id: str, x_vsoul_operator: str | None = Header(default=None)):
    _authorize(job_id, "view", x_vsoul_operator)
    job = _job(job_id)
    return FileResponse(_source(job_id, job), filename=Path(_summary(job_id, job)["original_filename"]).name,
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.get("/jobs/{job_id}/preview")
async def private_preview(job_id: str, x_vsoul_operator: str | None = Header(default=None)):
    _authorize(job_id, "view", x_vsoul_operator)
    job = _job(job_id)
    if job.get("status") not in {"needs_review", "qualification_review", "done"}:
        raise HTTPException(409, "Candidate is not ready for photographic review")
    path = _candidate(job_id, job)
    return FileResponse(path, media_type="image/png", filename="private-preview.png",
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


class SemanticResume(BaseModel):
    reviewed_sha256: str = Field(pattern=r"^[a-f0-9]{64}$")


@router.post("/jobs/{job_id}/semantic-resume")
async def semantic_resume(job_id: str, body: SemanticResume, x_vsoul_operator: str | None = Header(default=None)):
    from pipelines.qwen_studio_admission import require_studio_uniform_admission
    from pipelines.qwen_studio_background import resume_studio_semantic_review
    from pipelines.studio_semantic_evidence import load_reviewed_semantics

    _authorize(job_id, "semantic_resume", x_vsoul_operator)
    job = _job(job_id)
    if job.get("status") != "needs_review" or job.get("stage") != "awaiting_semantic_review":
        raise HTTPException(409, "The private job is not awaiting semantic review")
    root = (authority._ROOT / "scratch/uniform_qualification").resolve()
    directory = root / job_id / "pilot_artifacts"
    if directory.resolve() != directory:
        raise HTTPException(409, "The semantic review directory must be job-local")
    try:
        await asyncio.to_thread(require_studio_uniform_admission)
        evidence = await asyncio.to_thread(load_reviewed_semantics, directory, body.reviewed_sha256)
        _authorize(job_id, "semantic_resume", x_vsoul_operator, once=True)
        finding = await asyncio.to_thread(resume_studio_semantic_review, job_store, job_id, directory, evidence)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    if finding["status"] == "REVIEW_REQUIRED":
        raise HTTPException(409, finding["reason"])
    return {"job_id": job_id, "status": "needs_review", "message": "Photographic preview requires explicit approval"}


@router.post("/jobs/{job_id}/approve")
async def approve_private(job_id: str, body: Approval, x_vsoul_operator: str | None = Header(default=None)):
    # Validate correctable form errors before consuming a one-shot decision
    # grant. The credential is still consumed atomically before the state
    # transition, so concurrent or replayed approvals cannot succeed twice.
    _authorize(job_id, "approve", x_vsoul_operator)
    job = _job(job_id)
    if job.get("status") not in {"needs_review", "qualification_review"}:
        raise HTTPException(409, "Candidate is no longer awaiting review")
    if neck_compositing_blocked(job):
        raise HTTPException(409, "Resolve the neck compositing finding before approval")
    if body.checklist.keys() != dict.fromkeys(CHECKS).keys():
        raise HTTPException(422, "Complete every photographic checklist item")
    try:
        validate_checklist(body.checklist)
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(422, str(exc)) from exc
    grant = _authorize(job_id, "approve", x_vsoul_operator, once=True)
    try:
        # This is the one validated state-transition service. Its hash check
        # binds approval to the exact image shown in the browser.
        approve_reviewed_job(job_store, job_id, checklist=body.checklist,
                             reviewed_sha256=body.reviewed_sha256,
                             operator_approval=body.operator_approval,
                             operator_identity=grant.get("operator"))
    except job_store.JobStoreUnavailable as exc:
        raise HTTPException(503, "Private approval state could not be confirmed; refresh safely") from exc
    except (ValueError, KeyError, TypeError) as exc:
        raise HTTPException(409, str(exc)) from exc
    job_store.update_job(job_id, private_qualification=True, result_url="", school_id_delivery_eligible=False)
    return {"job_id": job_id, "status": "approved_private", "message": "Approved for private qualification review only"}


@router.post("/jobs/{job_id}/reject")
async def reject_private(job_id: str, body: Rejection, x_vsoul_operator: str | None = Header(default=None)):
    grant = _authorize(job_id, "reject", x_vsoul_operator, once=True)
    job = _job(job_id)
    if job.get("status") not in {"needs_review", "qualification_review"}:
        raise HTTPException(409, "Candidate is no longer awaiting review")
    try:
        job_store.update_job(job_id, strict=True, status="rejected", stage="rejected", progress=100,
                             result_url="", output_path="", private_qualification=True,
                             operator_rejection={"reason": body.reason.strip(), "operator": grant.get("operator")})
    except job_store.JobStoreUnavailable as exc:
        raise HTTPException(503, "Private rejection could not be confirmed; refresh safely") from exc
    return {"job_id": job_id, "status": "rejected", "message": "Candidate rejected"}


@router.get("/jobs/{job_id}/download")
async def download_approved_private(job_id: str, x_vsoul_operator: str | None = Header(default=None)):
    _authorize(job_id, "download", x_vsoul_operator)
    job = _job(job_id)
    review = job.get("school_id_review") or {}
    if job.get("status") != "done" or review.get("operator_approved") is not True or not job.get("private_qualification"):
        raise HTTPException(403, "Only an explicitly approved private result can be downloaded")
    path = _candidate(job_id, job)
    if hashlib.sha256(path.read_bytes()).hexdigest() != review.get("candidate_sha256"):
        raise HTTPException(409, "Approved candidate hash no longer matches")
    name = Path(_summary(job_id, job)["original_filename"]).name
    return FileResponse(path, media_type="image/png", filename=f"{Path(name).stem}.png",
                        headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})


@router.post("/zip")
async def private_approved_zip(body: PrivateZip):
    # Every member has its own exact-job download credential; no approve-all
    # shortcut exists and unapproved jobs are omitted.
    approved = []
    seen = set()
    for item in body.items:
        _authorize(item.job_id, "download", item.authority)
        job = _job(item.job_id)
        review = job.get("school_id_review") or {}
        if job.get("status") != "done" or review.get("operator_approved") is not True or not job.get("private_qualification"):
            continue
        path = _candidate(item.job_id, job)
        if hashlib.sha256(path.read_bytes()).hexdigest() != review.get("candidate_sha256"):
            raise HTTPException(409, f"Approved candidate hash no longer matches: {item.job_id}")
        original = Path(_summary(item.job_id, job)["original_filename"]).name
        stem = Path(original).stem or item.job_id[:8]
        ext = ".png"
        name = f"{stem}{ext}"
        count = 0
        while name.casefold() in seen:
            count += 1
            name = f"{stem}_{count}{ext}"
        seen.add(name.casefold())
        approved.append((name, path))
    if not approved:
        raise HTTPException(404, "No approved private photographs in this selection")
    memory = io.BytesIO()
    with zipfile.ZipFile(memory, "w", compression=zipfile.ZIP_STORED) as archive:
        for name, path in approved:
            archive.write(path, arcname=name)
    memory.seek(0)
    return StreamingResponse(memory, media_type="application/zip",
                             headers={"Content-Disposition": 'attachment; filename="vsoul_private_approved.zip"',
                                      "Cache-Control": "no-store"})
