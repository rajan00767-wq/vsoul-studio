"""Submit one real GPU job through the existing ASGI upload contract."""

import asyncio
import json
import os
from pathlib import Path
import sys

from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from api import uniform_submission
from api.fashn_live_delivery import SCOPE, complete_live_job


class IsolatedQueue:
    def __init__(self):
        self.jobs = {}

    def create_job(self, job_id, job):
        self.jobs[job_id] = job

    def push_to_queue_priority(self, job_id, priority):
        assert self.jobs[job_id]["status"] == "queued" and priority == "high"
        return 1

    def get_job(self, job_id):
        return self.jobs[job_id]

    def update_job(self, job_id, **values):
        self.jobs[job_id].update(values)


async def run():
    os.environ["VSOUL_ENABLE_FASHN_LIVE_REVIEW"] = "1"
    case = SCOPE.parent / "v13_3_25" / "pilot-2956c4c3ca236ec2"
    queue = IsolatedQueue()
    uniform_submission._js = queue
    uploads = SCOPE / "contract_uploads"
    uploads.mkdir(exist_ok=True)
    uniform_submission.UPLOADS_DIR = uploads
    app = FastAPI()
    app.post("/api/uniform")(uniform_submission.uniform_swap)
    async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
        response = await client.post(
            "/api/uniform", data={"engine": "fashn_live_review", "bg_color": "255,255,255"},
            files={
                "person_file": ("original.png", (case / "original.png").read_bytes(), "image/png"),
                "uniform_file": ("uniform_reference.png", (case / "uniform_reference.png").read_bytes(), "image/png"),
            },
        )
    response.raise_for_status()
    reply = response.json()
    job_id = reply["job_id"]
    assert reply["status"] == "queued"
    print(f"Queued live GPU job {job_id}", flush=True)
    queue.update_job(job_id, status="processing")
    await complete_live_job(job_id, queue.get_job(job_id), queue, destination=SCOPE / "contract_review")
    final = queue.get_job(job_id)
    assert final["status"] == "needs_review" and not final["result_url"]
    assert final["original_filename"] == "original.png"
    receipt = {"submission": reply, "final": final, "queue": "isolated in-memory stand-in",
               "worker": json.loads((SCOPE / "jobs" / job_id / "live_result.json").read_bytes())}
    with (SCOPE / "live_api_receipt.json").open("x", encoding="utf-8") as stream:
        json.dump(receipt, stream, indent=2)


if __name__ == "__main__":
    asyncio.run(run())
