"""Uniform upload contract shared by the API and isolated integration check."""

import json
import os
import secrets
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import File, Form, HTTPException, Request, Response, UploadFile

import job_store as _js
from api import session_ownership
from scripts.school_id_profile import SchoolIDProfile

UPLOADS_DIR = Path("uploads")
PRIVATE_QUALIFICATION_DIR = Path("scratch/uniform_qualification")

# Mirrors api/routes.py's _MAX_QUEUE_LENGTH. Duplicated rather than imported
# to avoid a routes.py <-> uniform_submission.py import cycle (routes.py
# already imports uniform_swap/uniform_batch from here).
_MAX_QUEUE_LENGTH = 20


async def uniform_swap(
    person_file: UploadFile = File(...),
    uniform_file: UploadFile = File(...),
    bg_color: str = Form("4,126,246"),
    engine: str = Form("qwen-image-edit"),
    generation_mode: str = Form("quality"),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    strategy: Optional[str] = Form(None),
    latent_lock: Optional[str] = Form(None),
    rgb_restoration: Optional[str] = Form(None),
    school_id_profile: Optional[str] = Form(None),
    collar_type: str = Form("UNKNOWN"),
    request: Request = None,
    response: Response = None,
    priority: str = Form("high"),
    seed: Optional[int] = Form(None),
):
    if engine.strip().lower() in {"catvton", "vton", "idm_vton"}:
        raise HTTPException(403, "COMMERCIAL_LICENSE_BLOCKED: Legacy virtual try-on is unavailable")
    if os.getenv("VSOUL_LIVE_ONLY") == "1" and engine != "fashn_live_review":
        raise HTTPException(403, "This server only accepts live FASHN review")
    school = None
    if school_id_profile is not None:
        if engine != "fashn_live_review":
            raise HTTPException(400, "School-ID options require live FASHN review")
        try:
            school = asdict(SchoolIDProfile(**json.loads(school_id_profile)))
        except (ValueError, TypeError) as exc:
            raise HTTPException(400, "Invalid school-ID profile") from exc
    for uf in (person_file, uniform_file):
        if not (uf.content_type or "").startswith("image/"):
            raise HTTPException(400, f"Not an image: {uf.content_type}")

    # This path pushes at priority="high" below, so with no admission
    # control it would queue-jump ahead of /upload and /qwen traffic
    # without bound (a single /uniform/batch call enqueues up to 20 of
    # these at once -- see uniform_batch).
    q_len = _js.queue_length()
    if q_len >= _MAX_QUEUE_LENGTH:
        raise HTTPException(503,
            f"Server queue is full ({q_len} jobs). Please try again in a few minutes.")

    job_id = str(uuid.uuid4())
    pilot_authorized = getattr(getattr(request, "state", None), "internal_pilot_authorized", False) is True
    upload_dir = UPLOADS_DIR
    if pilot_authorized:
        upload_dir = PRIVATE_QUALIFICATION_DIR / job_id / "pilot_uploads"
        upload_dir.mkdir(parents=True, exist_ok=False)
    person_name = Path(person_file.filename or "person.png").name
    uniform_name = Path(uniform_file.filename or "uniform.png").name
    person_path = upload_dir / f"{job_id}_{person_name}"
    uniform_path = upload_dir / f"{job_id}_{uniform_name}"
    if person_name.casefold() == uniform_name.casefold():
        uniform_path = upload_dir / f"{job_id}_reference_{uniform_name}"

    public = not pilot_authorized and os.getenv("VSOUL_LOCAL_DESKTOP") == "1"
    if public and not _js.health_check():
        raise HTTPException(503, "Queue unavailable")
    limit = 20 * 1024 * 1024
    person_data = await person_file.read(limit + 1)
    reference_data = await uniform_file.read(limit + 1)
    if max(len(person_data), len(reference_data)) > limit:
        raise HTTPException(413, "Each image must be at most 20 MiB")
    try:
        person_path.write_bytes(person_data)
        uniform_path.write_bytes(reference_data)
    except OSError:
        person_path.unlink(missing_ok=True)
        uniform_path.unlink(missing_ok=True)
        raise

    # CPU-only pre-queue intake gate (Session 58). Disabled by default
    # (VSOUL_INTAKE_GATE_ENABLED=0); pilot/qualification uploads skip it,
    # same as session ownership below, since an operator already controls
    # exactly what they submit there. A rejected photo never reaches
    # _js.create_job or the queue -- no job record, no GPU slot spent.
    from pipelines.phase2_planner import is_intake_gate_enabled, validate_uniform_intake

    if not pilot_authorized and is_intake_gate_enabled():
        import numpy as np
        from PIL import Image as _PILImage

        with _PILImage.open(person_path) as _person_im:
            rgb = np.array(_person_im.convert("RGB"))
            gate = (validate_uniform_intake(rgb, id_aspect=school["width"] / school["height"])
                    if school else validate_uniform_intake(rgb))
        if not gate["allow_queue"]:
            person_path.unlink(missing_ok=True)
            uniform_path.unlink(missing_ok=True)
            raise HTTPException(503 if gate["disposition"] == "SERVICE_UNAVAILABLE" else 422, detail={
                "disposition": gate["disposition"], "reasons": gate["reasons"],
            })

    # Session ownership binding (Session 36): every normal (non-pilot) job
    # records which browser session created it, so job_id possession alone
    # never authorizes access elsewhere. Pilot jobs skip this -- they already
    # have their own operator-grant access control (api/private_operator.py).
    from api import client_uniform
    owner_fields = {}
    new_cookie_value = None
    if not pilot_authorized:
        # A browser cannot return the first accepted job's cookie until
        # the batch response arrives. Reuse it only within this request.
        existing_cookie = getattr(getattr(request, "state", None), "uniform_owner_cookie", None)
        if existing_cookie is None and request is not None:
            existing_cookie = request.cookies.get(session_ownership.COOKIE_NAME)
        token, is_new_token = session_ownership.mint_or_reuse_token(existing_cookie)
        owner_salt = secrets.token_hex(16)
        owner_fields = {
            "owner_session_salt": owner_salt,
            "owner_session_hash": session_ownership.hash_token(token, owner_salt),
        }
        if is_new_token:
            new_cookie_value = session_ownership.issue_cookie_value(token, int(time.time()))

    job = {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "Job queued",
        "stage": "queued",
        "input_path": str(person_path),
        "output_path": None,
        "original_filename": person_name,
        **({"private_qualification": True} if pilot_authorized else {}),
        **owner_fields,
        "metadata": {
            "type": "uniform_swap",
            "uniform_path": str(uniform_path),
            "bg_color": bg_color,
            "engine": engine,
            **({"client_direct": True} if not pilot_authorized and request is not None
               and engine == "qwen-image-edit" and client_uniform.enabled() else {}),
            "generation_mode": generation_mode,
            "width": width or (600 if engine == "qwen-image-edit" else 800),
            "height": height or (800 if engine == "qwen-image-edit" else 1024),
            "collar_type": collar_type if isinstance(collar_type, str) else "UNKNOWN",
            "conditioning_strategy": strategy or "original_baseline",
            "latent_identity_lock": latent_lock or "off",
            "rgb_identity_restoration": rgb_restoration or "adaptive",
            "download_name": person_name,
            **({"seed": seed} if isinstance(seed, int) else {}),
            **({"internal_pilot_authorized": True}
               if pilot_authorized else {}),
            **({"school_id_profile": school} if school is not None else {}),
        },
        "_ts": time.time(),
    }
    priority = priority if priority in ("normal", "bulk", "high") else "high"
    if public:
        try:
            queue_pos = _js.submit_public_uniform(job_id, job, priority)
        except _js.JobStoreUnavailable as exc:
            # A lost acknowledgement can occur after commit. Preserve inputs
            # for a possibly queued job until the normal retention sweep.
            raise HTTPException(503, "Queue submission unconfirmed") from exc
    else:
        _js.create_job(job_id, job)
        queue_pos = _js.push_to_queue_priority(job_id, priority)
    if new_cookie_value is not None and response is not None:
        if request is not None:
            request.state.uniform_owner_cookie = new_cookie_value
        response.set_cookie(
            session_ownership.COOKIE_NAME,
            new_cookie_value,
            httponly=True,
            samesite="lax",
            secure=bool(request and request.url.scheme == "https"),
            max_age=session_ownership.SESSION_MAX_AGE_SECONDS,
        )
    base = str(request.base_url).rstrip("/") if request else ""
    return {
        "job_id": job_id,
        "status": "queued",
        "queue_position": queue_pos,
        "message": "Images uploaded, processing queued",
        "poll_url": f"{base}/api/job/{job_id}",
    }


async def uniform_batch(
    request: Request,
    person_files: list[UploadFile] = File(...),
    uniform_file: UploadFile = File(...),
    bg_color: str = Form("white"),
    school_id_profile: Optional[str] = Form(None),
    response: Response = None,
):
    if not 1 <= len(person_files) <= 20:
        raise HTTPException(400, "Supply 1 to 20 student photos")
    if any(not (f.content_type or "").startswith("image/") for f in [*person_files, uniform_file]):
        raise HTTPException(400, "All batch files must be images")
    from api import client_uniform
    direct_batch = (client_uniform.enabled() and os.getenv("VSOUL_LIVE_ONLY") != "1"
                    and not getattr(request.state, "internal_pilot_authorized", False))
    if direct_batch and school_id_profile is not None:
        raise HTTPException(400, "The direct portrait workflow does not accept a card layout.")
    jobs = []
    rejected = []
    review = []
    for index, person in enumerate(person_files):
        await uniform_file.seek(0)
        try:
            jobs.append(await uniform_swap(
                person, uniform_file, bg_color, "qwen-image-edit" if direct_batch else "fashn_live_review", "quality",
                width=None, height=None, strategy=None, latent_lock=None, rgb_restoration=None,
                school_id_profile=school_id_profile, request=request, response=response,
            ))
        except HTTPException as error:
            # Intake-gate rejection (Session 58) or another per-file 4xx/5xx:
            # record it and keep validating/queuing the rest of the batch
            # independently, rather than aborting the whole upload.
            detail = error.detail if isinstance(error.detail, dict) else {"reasons": [str(error.detail)]}
            if detail.get("disposition") == "SERVICE_UNAVAILABLE":
                if not jobs:
                    raise
                # Do not lose the identifiers of jobs accepted before an outage.
                return {"jobs": jobs, "batch_size": len(jobs), "rejected": rejected,
                        "review_required": review, "service_error": detail,
                        "unprocessed": [p.filename for p in person_files[index:]]}
            pending = review if not direct_batch and detail.get('disposition') == 'REVIEW_REQUIRED' else rejected
            pending.append({
                "filename": person.filename, "status_code": error.status_code,
                "reasons": detail.get("reasons", []),
            })
    return {"jobs": jobs, "batch_size": len(jobs), "rejected": rejected, "review_required": review}
