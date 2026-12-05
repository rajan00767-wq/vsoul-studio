"""Uniform upload contract shared by the API and isolated integration check."""

import json
import os
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import File, Form, HTTPException, Request, UploadFile

import job_store as _js
from scripts.school_id_profile import SchoolIDProfile

UPLOADS_DIR = Path("uploads")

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
    person_name = Path(person_file.filename or "person.png").name
    uniform_name = Path(uniform_file.filename or "uniform.png").name
    person_path = UPLOADS_DIR / f"{job_id}_{person_name}"
    uniform_path = UPLOADS_DIR / f"{job_id}_{uniform_name}"
    if person_name.casefold() == uniform_name.casefold():
        uniform_path = UPLOADS_DIR / f"{job_id}_reference_{uniform_name}"

    person_path.write_bytes(await person_file.read())
    uniform_path.write_bytes(await uniform_file.read())

    _js.create_job(job_id, {
        "job_id": job_id,
        "status": "queued",
        "progress": 0,
        "message": "Job queued",
        "stage": "queued",
        "input_path": str(person_path),
        "output_path": None,
        "original_filename": person_name,
        "metadata": {
            "type": "uniform_swap",
            "uniform_path": str(uniform_path),
            "bg_color": bg_color,
            "engine": engine,
            "generation_mode": generation_mode,
            "width": width or (600 if engine == "qwen-image-edit" else 800),
            "height": height or (800 if engine == "qwen-image-edit" else 1024),
            "collar_type": collar_type if isinstance(collar_type, str) else "UNKNOWN",
            "conditioning_strategy": strategy or "original_baseline",
            "latent_identity_lock": latent_lock or "off",
            "rgb_identity_restoration": rgb_restoration or "adaptive",
            "download_name": person_name,
            **({"school_id_profile": school} if school is not None else {}),
        },
        "_ts": time.time(),
    })
    queue_pos = _js.push_to_queue_priority(job_id, "high")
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
):
    if not 1 <= len(person_files) <= 20:
        raise HTTPException(400, "Supply 1 to 20 student photos")
    if any(not (f.content_type or "").startswith("image/") for f in [*person_files, uniform_file]):
        raise HTTPException(400, "All batch files must be images")
    jobs = []
    for person in person_files:
        await uniform_file.seek(0)
        jobs.append(await uniform_swap(
            person, uniform_file, bg_color, "fashn_live_review", "quality",
            width=None, height=None, strategy=None, latent_lock=None, rgb_restoration=None,
            school_id_profile=school_id_profile, request=request,
        ))
    return {"jobs": jobs, "batch_size": len(jobs)}
