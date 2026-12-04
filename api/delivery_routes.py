"""Uniform delivery polling and export routes shared by both server modes."""

import asyncio
import time
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import job_store as _js
from api.batch_delivery import approved_archive_key, approved_entries, build_approved_archive
from utils.job_eta import estimate_job_time
from utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

@router.get("/job/{job_id}", response_model=dict)
async def get_job_status(job_id: str):
    loop = asyncio.get_event_loop()
    job = await loop.run_in_executor(None, _js.get_job, job_id)
    if not job:
        raise HTTPException(404, f"Job {job_id} not found")
    metadata = job.get("metadata") or {}
    if isinstance(metadata, str):
        try:
            import json
            metadata = json.loads(metadata)
        except ValueError:
            metadata = {}
    if job.get("private_qualification") or metadata.get("type") == "qwen_uniform_internal_qualification":
        # Public polling can never reveal private source/candidate paths,
        # checklist evidence or result URLs.
        return {"job_id": job_id, "status": job.get("status"), "progress": int(job.get("progress") or 0),
                "stage": job.get("stage"), "message": job.get("message") or "Private operator review required"}

    # Add live queue position for queued jobs (so frontend can show "#3 in queue")
    if job.get("status") == "queued":
        job["queue_position"] = await loop.run_in_executor(None, _js.queue_position, job_id)
    else:
        job["queue_position"] = 0

    job.update(estimate_job_time(job, job["queue_position"]))

    # Strip internal keys
    return {k: v for k, v in job.items() if not k.startswith("_")}


@router.get("/jobs/{job_id}", response_model=dict)
async def get_job_status_alias(job_id: str):
    """Alias for /job/{job_id} — frontend polls plural form."""
    return await get_job_status(job_id)


ZIPS_DIR = Path("outputs/zips")
zip_jobs: dict = {}   # In-memory ZIP state (short-lived; no Redis needed)


class ZipRequest(BaseModel):
    job_ids: List[str]


@router.post("/zip")
async def create_zip(req: ZipRequest, request: Request):
    if not req.job_ids:
        raise HTTPException(400, "No job_ids provided")

    loop = asyncio.get_event_loop()
    entries = await loop.run_in_executor(None, approved_entries, req.job_ids, _js.get_job)

    if not entries:
        raise HTTPException(404, "No completed jobs found")

    # Cache by the approved archive contents selected for this request.
    zip_id   = approved_archive_key(entries)
    zip_path = str(ZIPS_DIR / f"{zip_id}.zip")
    base_url = str(request.base_url).rstrip("/")
    dl_url   = f"{base_url}/api/zip/{zip_id}/download"

    # Return the cached ZIP immediately if it still exists on disk
    zj = zip_jobs.get(zip_id)
    if zj and zj["status"] == "done" and Path(zip_path).exists():
        logger.info("[ZIP] cache hit %s — %d files", zip_id[:8], len(entries))
        return {
            "zip_id":  zip_id,
            "count":   len(entries),
            "status":  "done",
            "url":     dl_url,
            "added":   zj.get("added", len(entries)),
            "skipped": zj.get("skipped", 0),
        }

    # Build ZIP synchronously in executor.
    # With ZIP_STORED + zf.write() this is essentially a raw file-copy:
    # ~0.5–2 s for 100 enhanced images (300–800 KB each) on any modern disk.
    zip_jobs[zip_id] = {
        "status":     "building",
        "path":       zip_path,
        "created_at": time.time(),
        "count":      len(entries),
        "added":      0,
        "skipped":    0,
    }
    logger.info("[ZIP] building %s — %d files", zip_id[:8], len(entries))

    try:
        added, skipped = await loop.run_in_executor(
            None, build_approved_archive, entries, zip_path
        )
    except Exception as exc:
        zip_jobs[zip_id].update(status="failed", error=str(exc))
        logger.exception("[ZIP] build failed: %s", exc)
        raise HTTPException(500, f"ZIP build failed: {exc}")

    if added == 0:
        zip_jobs[zip_id].update(status="failed", error="No output files found")
        raise HTTPException(500, "No output files could be added to ZIP")

    zip_jobs[zip_id].update(status="done", added=added, skipped=skipped)
    logger.info("[ZIP] %s ready — added=%d skipped=%d", zip_id[:8], added, skipped)

    return {
        "zip_id":  zip_id,
        "count":   len(entries),
        "status":  "done",
        "url":     dl_url,
        "added":   added,
        "skipped": skipped,
    }


@router.get("/zip/{zip_id}")
async def get_zip(zip_id: str, request: Request):
    zj = zip_jobs.get(zip_id)
    if not zj:
        raise HTTPException(404, "ZIP not found")
    if zj["status"] in ("pending", "building"):
        return JSONResponse({"status": "pending", "count": zj.get("count", 0)},
                            status_code=202)
    if zj["status"] == "failed":
        raise HTTPException(500, zj.get("error", "ZIP generation failed"))

    base = str(request.base_url).rstrip("/")
    url  = f"{base}/api/zip/{zip_id}/download"
    return JSONResponse({
        "status":  "done",
        "url":     url,
        "added":   zj.get("added", 0),
        "skipped": zj.get("skipped", 0),
    })


@router.get("/zip/{zip_id}/download")
async def download_zip(zip_id: str):
    zj = zip_jobs.get(zip_id)
    if not zj or zj["status"] != "done":
        raise HTTPException(404, "ZIP not ready")
    p = Path(zj["path"])
    if not p.exists():
        raise HTTPException(404, "ZIP file missing on server")
    return FileResponse(str(p), media_type="application/zip",
                        filename=f"enhanced_{zip_id[:8]}.zip")
