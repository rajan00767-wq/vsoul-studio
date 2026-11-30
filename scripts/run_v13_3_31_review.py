"""Verify an explicit operator approval through the real approved-only ZIP API."""

import argparse
import asyncio
import hashlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from zipfile import ZipFile

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from api.school_id_review import approve_reviewed_job, validate_checklist

PRIOR = ROOT / "outputs/production_acceptance/v13_3_30"
DEST = PRIOR.with_name("v13_3_31")
BOY = "49dc0694-cab8-49a2-9ba7-ea007e21b5fb"


def findings(notes):
    return {name: {"status": status, "note": note} for name, (status, note) in notes.items()}


BOY_REVIEW = findings({
    "identity": ("pass", "Face, hair and slight smile are recognizable against the source."),
    "uniform": ("accepted_with_note", "The school checks and navy collar resemble the reference. Plaid bends at the shoulders."),
    "collar_placket": ("accepted_with_note", "Visible inner placket irregularity was disclosed with the approval request."),
    "original_clothing_leakage": ("pass", "The original solid shirt is not visible in the candidate."),
    "hair_accessories": ("pass", "The short hair silhouette is recognizable. No visible accessories required preservation."),
    "lighting": ("pass", "Even facial lighting and natural complexion at review scale."),
    "camera_facing": ("pass", "Natural frontal appearance with a slight smile."),
    "background": ("pass", "Requested HEX background verified against the generated master."),
    "framing": ("pass", "Requested 384 × 480 px at 240 DPI with a clear crown and upper chest."),
    "source_resolution": ("pass", "Effective face height 241.14 px passed the output detail guard."),
})
RIBBON_REVIEW = findings({
    "identity": ("pass", "The face and smile are recognizable."),
    "uniform": ("review_required", "The checked fabric remains distorted at the shoulder."),
    "collar_placket": ("review_required", "The collar opening and placket are irregular."),
    "original_clothing_leakage": ("review_required", "Fine hair and shoulder boundaries require closer inspection."),
    "hair_accessories": ("review_required", "White ribbon remains visible. Its long tail reaches the crop edge."),
    "lighting": ("pass", "Complexion and original smile remain recognizable."),
    "camera_facing": ("pass", "Natural camera-facing appearance."),
    "background": ("pass", "Requested HEX background verified against the generated master."),
    "framing": ("review_required", "The crop edge reaches the ribbon tail."),
    "source_resolution": ("pass", "Effective face height 210.45 px passed the output detail guard."),
})


async def verify(approved_sha256):
    os.environ.update(VSOUL_LIVE_ONLY="1", VSOUL_LIVE_REDIS_URL="redis://127.0.0.1:6391/15")
    import job_store
    import main
    from api import delivery_routes

    if not job_store.health_check() or job_store.queue_length():
        raise RuntimeError("Dedicated development Redis is unavailable or not empty")
    jobs = json.loads((PRIOR / "app_batch_receipt.json").read_bytes())["jobs"]
    assert jobs[0]["job_id"] == BOY and all(job["status"] == "needs_review" for job in jobs)
    for job in jobs:
        job_store.create_job(job["job_id"], job)
    validate_checklist(RIBBON_REVIEW)
    candidate = PRIOR / "jobs" / BOY / "school_id.png"
    worker_candidate = Path(jobs[0]["diagnostic_path"])
    if candidate.read_bytes() != worker_candidate.read_bytes():
        raise RuntimeError("Stored preview differs from reviewed candidate")
    delivery_routes.ZIPS_DIR = DEST / "archives"
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=8031, log_level="info"))
    task = asyncio.create_task(server.serve())
    try:
        for _ in range(100):
            if server.started:
                break
            if task.done():
                raise RuntimeError("Development server failed to start")
            await asyncio.sleep(.1)
        ids = [job["job_id"] for job in jobs]
        async with httpx.AsyncClient(base_url="http://127.0.0.1:8031") as client:
            excluded = await client.post("/api/zip", json={"job_ids": ids})
            assert excluded.status_code == 404
            approve_reviewed_job(job_store, BOY, checklist=BOY_REVIEW,
                                 reviewed_sha256=approved_sha256, operator_approval=True)
            response = (await client.post("/api/zip", json={"job_ids": ids})).raise_for_status().json()
            blob = (await client.get(response["url"])).raise_for_status().content
            with ZipFile(BytesIO(blob)) as archive:
                assert archive.namelist() == ["short_hair.png"]
                assert hashlib.sha256(archive.read("short_hair.png")).hexdigest() == approved_sha256
            (DEST / "approved_school_id.zip").write_bytes(blob)
            receipt = {"approved_by_user": True, "job_id": BOY, "candidate_sha256": approved_sha256,
                       "blocked_before_approval": excluded.status_code, "export": response,
                       "checklists": {BOY: BOY_REVIEW, ids[1]: RIBBON_REVIEW}, "backend": "isolated Redis"}
            (DEST / "approved_export_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    finally:
        server.should_exit = True
        await task


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--operator-approved-sha256", required=True)
    asyncio.run(verify(parser.parse_args().operator_approved_sha256))
