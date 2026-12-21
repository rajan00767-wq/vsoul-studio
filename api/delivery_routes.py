"""Uniform delivery polling and export routes shared by both server modes."""

import asyncio
import hashlib
import time
from pathlib import Path
from typing import List

from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel

import job_store as _js
from api import session_ownership
from api.batch_delivery import approved_archive_key, approved_entries, build_approved_archive
from utils.job_eta import estimate_job_time
from utils.logger import get_logger

router = APIRouter()
logger = get_logger(__name__)

@router.get("/job/{job_id}", response_model=dict)
async def get_job_status(job_id: str, request: Request):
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

    # Session ownership (Session 36): job_id possession alone must not
    # authorize access to a normal Studio job. Out of scope for any other
    # job type (Enhance/Bulk/legacy orchestrator), which this returns True
    # for unconditionally -- see session_ownership.require_ownership.
    if not session_ownership.require_ownership(request.cookies.get(session_ownership.COOKIE_NAME), job):
        raise HTTPException(404, f"Job {job_id} not found")

    # Add live queue position for queued jobs (so frontend can show "#3 in queue")
    if job.get("status") == "queued":
        job["queue_position"] = await loop.run_in_executor(None, _js.queue_position, job_id)
    else:
        job["queue_position"] = 0

    job.update(estimate_job_time(job, job["queue_position"]))

    # Strip internal keys
    return session_ownership.public_status(job, job_id)


@router.get("/jobs/{job_id}", response_model=dict)
async def get_job_status_alias(job_id: str, request: Request):
    """Alias for /job/{job_id} — frontend polls plural form."""
    return await get_job_status(job_id, request)


ZIPS_DIR = Path("outputs/zips")
zip_jobs: dict = {}   # In-memory ZIP state (short-lived; no Redis needed)


class ZipRequest(BaseModel):
    job_ids: List[str]


@router.post("/zip")
async def create_zip(req: ZipRequest, request: Request):
    if not req.job_ids:
        raise HTTPException(400, "No job_ids provided")
    # A repeated job_id must not produce two archive entries for the same
    # photograph under different suffixed names (dict.fromkeys preserves
    # the caller's order while dropping exact duplicates).
    job_ids = list(dict.fromkeys(req.job_ids))

    loop = asyncio.get_event_loop()
    requesting_cookie = request.cookies.get(session_ownership.COOKIE_NAME)

    # Mixed-owner rejection (Session 37): a selection naming even one
    # existing Studio job this session doesn't own is rejected outright,
    # not silently narrowed to a partial archive -- a caller who notices
    # fewer files than requested should never have to guess whether that
    # was "not approved yet" or "wasn't yours". Jobs that are missing,
    # pending, or of a type this mechanism doesn't cover are unaffected
    # and still fall through to approved_entries's existing status
    # filtering below.
    jobs = {}
    for job_id in job_ids:
        job = await loop.run_in_executor(None, _js.get_job, job_id)
        if not job:
            continue
        if not session_ownership.visible_to(request, job):
            raise HTTPException(403, "Selection is unavailable")
        jobs[job_id] = job

    entries = approved_entries(job_ids, jobs.get, requesting_cookie=requesting_cookie)
    if not entries:
        raise HTTPException(404, "No completed jobs found")
    members = {jid: (job["output_path"], session_ownership.approved_sha256(job))
               for jid, job in jobs.items() if job.get("status") == "done" and job.get("output_path")}
    verify_hashes = {str(path): digest for path, digest in members.values() if digest}
    zip_id = approved_archive_key([entries, members])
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
        "members":    members,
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
            None, lambda: build_approved_archive(entries, zip_path, verify_hashes=verify_hashes)
        )
    except Exception as exc:
        zip_jobs[zip_id].update(status="failed", error=str(exc))
        logger.exception("[ZIP] build failed: %s", exc)
        raise HTTPException(500, f"ZIP build failed: {exc}")

    if added == 0:
        zip_jobs[zip_id].update(status="failed", error="No output files found")
        raise HTTPException(500, "No output files could be added to ZIP")

    digest = await asyncio.to_thread(_zip_digest, zip_path)
    zip_jobs[zip_id].update(status="done", added=added, skipped=skipped, digest=digest)
    logger.info("[ZIP] %s ready — added=%d skipped=%d", zip_id[:8], added, skipped)

    return {
        "zip_id":  zip_id,
        "count":   len(entries),
        "status":  "done",
        "url":     dl_url,
        "added":   added,
        "skipped": skipped,
    }


def _zip_digest(path):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


async def _owned_zip(zip_id, request):
    record = zip_jobs.get(zip_id)
    if not record or not record.get("members"):
        raise HTTPException(404, "ZIP not found")
    for jid, (path, digest) in record["members"].items():
        job = await asyncio.to_thread(_js.get_job, jid)
        if (not job or job.get("status") != "done" or job.get("output_path") != path
                or not session_ownership.visible_to(request, job)
                or session_ownership.approved_sha256(job) != digest):
            raise HTTPException(404, "ZIP not found")
    return record


@router.get("/zip/{zip_id}")
async def get_zip(zip_id: str, request: Request):
    zj = await _owned_zip(zip_id, request)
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
async def download_zip(zip_id: str, request: Request):
    zj = await _owned_zip(zip_id, request)
    if not zj or zj["status"] != "done":
        raise HTTPException(404, "ZIP not ready")
    p = Path(zj["path"])
    if not p.exists():
        raise HTTPException(404, "ZIP file missing on server")
    if await asyncio.to_thread(_zip_digest, p) != zj["digest"]:
        raise HTTPException(409, "ZIP integrity check failed")
    return FileResponse(str(p), media_type="application/zip", headers={"Cache-Control": "private, no-store"},
                        filename=f"enhanced_{zip_id[:8]}.zip")


def expire_archives(cutoff):
    """Expire managed ZIPs after one day, including files left by a restart."""
    import re
    if ZIPS_DIR.is_dir() and not ZIPS_DIR.is_symlink() and not ZIPS_DIR.is_junction():
        for path in ZIPS_DIR.glob("*.zip"):
            if not re.fullmatch(r"[0-9a-f]{20}", path.stem):
                continue
            try:
                if path.is_file() and not path.is_symlink() and path.stat().st_mtime < cutoff:
                    path.unlink()
                    zip_jobs.pop(path.stem, None)
            except OSError:
                logger.warning("Could not expire a managed archive")
    for key, record in list(zip_jobs.items()):
        if record.get("created_at", cutoff) < cutoff and record.get("status") != "building":
            zip_jobs.pop(key, None)
