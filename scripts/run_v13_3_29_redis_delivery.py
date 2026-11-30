"""Run the actual upload handler and live worker against a dedicated Redis DB."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import sys
from time import perf_counter

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import job_store
from api import uniform_submission
from api.fashn_live_delivery import complete_live_job

DEST = ROOT / "outputs/production_acceptance/v13_3_29"
RECEIPT = DEST / "redis_batch.json"


async def submit():
    app = FastAPI()
    app.post("/api/uniform")(uniform_submission.uniform_swap)
    uploads = DEST / "uploads"
    uploads.mkdir(exist_ok=True)
    uniform_submission.UPLOADS_DIR = uploads
    cohort = DEST.with_name("v13_3_25")
    ids = ("pilot-2956c4c3ca236ec2", "pilot-f3e347666b311d00")
    garment = (cohort / ids[0] / "uniform_reference.png").read_bytes()
    submissions = []
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        for case, name, color in ((ids[0], "short_hair.png", "#E8F0F8"),
                                  (ids[0], "invalid_background.png", "#broken"),
                                  (ids[1], "pink_bow.png", "transparent")):
            response = await client.post("/api/uniform", data={
                "engine": "fashn_live_review", "bg_color": color,
                "school_id_profile": json.dumps({"width": 384, "height": 480, "dpi": 240, "lighting": "mild"}),
            }, files={
                "person_file": (name, (cohort / case / "original.png").read_bytes(), "image/png"),
                "uniform_file": ("uniform_reference.png", garment, "image/png"),
            })
            response.raise_for_status()
            submissions.append(response.json())
    with RECEIPT.open("x", encoding="utf-8") as stream:
        json.dump({"submitted": submissions, "completed": [], "backend": "Redis"}, stream, indent=2)


async def execute_next():
    batch = json.loads(RECEIPT.read_bytes())
    index = len(batch["completed"])
    expected = batch["submitted"][index]["job_id"]
    job_id = job_store.pop_from_queue(timeout=1)
    if job_id != expected:
        raise RuntimeError(f"Unexpected isolated Redis queue item: {job_id}")
    job = job_store.get_job(job_id)
    assert job["status"] == "queued"
    if index and batch["completed"][-1].get("worker_pid"):
        previous = batch["completed"][-1]["worker_pid"]
        events = json.loads((DEST / "wfp_generation_events.json").read_bytes())
        if not any(row["event_id"] == 5157 and row["process_id"] == previous for row in events):
            job_store.push_to_queue_priority(job_id, "high")
            raise RuntimeError("Collect the preceding GPU worker's WFP event before continuing")
    started = perf_counter()
    job_store.update_job(job_id, status="processing", stage="uniform_merge", progress=8)
    try:
        await complete_live_job(job_id, job, job_store, destination=DEST / "diagnostics")
    except Exception as exc:
        job_store.update_job(job_id, status="failed", stage="failed", progress=100, message=str(exc))
    final = job_store.get_job(job_id)
    row = {"queued": job, "processing_progress": 8, "final": final, "elapsed_seconds": perf_counter() - started}
    result = DEST / "jobs" / job_id / "live_result.json"
    if result.is_file():
        row["worker_pid"] = json.loads(result.read_bytes())["pid"]
    batch["completed"].append(row)
    RECEIPT.write_text(json.dumps(batch, indent=2), encoding="utf-8")
    print(final["status"], final["message"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("submit", "next"))
    args = parser.parse_args()
    job_store.REDIS_URL = "redis://127.0.0.1:6389/15"
    if not job_store.health_check() or job_store._r() is None:
        raise RuntimeError("Dedicated Redis instance unavailable")
    os.environ["VSOUL_ENABLE_FASHN_LIVE_REVIEW"] = "1"
    os.environ["VSOUL_SCHOOL_ID_RUNTIME"] = "1"
    asyncio.run(submit() if args.stage == "submit" else execute_next())
