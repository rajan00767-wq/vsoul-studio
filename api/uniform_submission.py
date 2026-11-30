"""Uniform upload contract shared by the API and isolated integration check."""

import json
import time
import uuid
from dataclasses import asdict
from pathlib import Path
from typing import Optional

from fastapi import File, Form, HTTPException, Request, UploadFile

import job_store as _js
from scripts.school_id_profile import SchoolIDProfile

UPLOADS_DIR = Path("uploads")


async def uniform_swap(
    person_file: UploadFile = File(...),
    uniform_file: UploadFile = File(...),
    bg_color: str = Form("4,126,246"),
    engine: str = Form("catvton"),
    generation_mode: str = Form("quality"),
    width: Optional[int] = Form(None),
    height: Optional[int] = Form(None),
    strategy: Optional[str] = Form(None),
    latent_lock: Optional[str] = Form(None),
    rgb_restoration: Optional[str] = Form(None),
    school_id_profile: Optional[str] = Form(None),
    request: Request = None,
):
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
            "width": width or 800,
            "height": height or 1024,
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
