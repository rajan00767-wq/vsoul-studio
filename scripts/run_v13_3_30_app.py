"""Verify the real application server and Redis with a live school-ID batch."""

import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from zipfile import ZipFile

import httpx
import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
DEST = ROOT / "outputs/production_acceptance/v13_3_30"
COHORT = DEST.with_name("v13_3_25")
ADDRESS = "http://127.0.0.1:8030"


async def verify():
    os.environ.update(VSOUL_LIVE_ONLY="1", VSOUL_FASHN_RESIDENT="1", VSOUL_SCHOOL_ID_RUNTIME="30",
                      VSOUL_ENABLE_FASHN_LIVE_REVIEW="1", VSOUL_LIVE_REDIS_URL="redis://127.0.0.1:6390/15")
    import main
    import job_store
    from api import delivery_routes, uniform_submission

    if not job_store.health_check() or job_store.queue_length():
        raise RuntimeError("Dedicated Redis is unavailable or not empty")
    uniform_submission.UPLOADS_DIR = DEST / "uploads"
    uniform_submission.UPLOADS_DIR.mkdir(exist_ok=True)
    delivery_routes.ZIPS_DIR = DEST / "approved_archives"
    server = uvicorn.Server(uvicorn.Config(main.app, host="127.0.0.1", port=8030, log_level="info"))
    task = asyncio.create_task(server.serve())
    try:
        started = perf_counter()
        while not server.started:
            if task.done() or perf_counter() - started > 20:
                raise RuntimeError("Application server did not start")
            await asyncio.sleep(.1)
        async with httpx.AsyncClient(base_url=ADDRESS, timeout=20) as client:
            schema = (await client.get("/openapi.json")).json()["paths"]
            assert "/api/uniform" in schema and "/api/zip" in schema
            assert "/api/qwen/uniform-swap" not in schema
            case = COHORT / "pilot-2956c4c3ca236ec2"
            source_b = COHORT / "pilot-c4b24da06340d85c" / "original.png"
            started = perf_counter()
            response = await client.post("/api/uniform/batch", data={
                "bg_color": "#E8F0F8", "school_id_profile": json.dumps({
                    "width": 384, "height": 480, "dpi": 240, "headroom": .07, "lighting": "mild",
                }),
            }, files=[
                ("person_files", ("short_hair.png", (case / "original.png").read_bytes(), "image/png")),
                ("person_files", ("white_ribbon.png", source_b.read_bytes(), "image/png")),
                ("uniform_file", ("checked_uniform.png", (case / "uniform_reference.png").read_bytes(), "image/png")),
            ])
            response.raise_for_status()
            batch = response.json()
            ids = [job["job_id"] for job in batch["jobs"]]
            assert len(ids) == 2
            transitions = {job_id: [] for job_id in ids}
            while perf_counter() - started < 360:
                jobs = [(await client.get(f"/api/job/{job_id}")).raise_for_status().json() for job_id in ids]
                assert sum(job["status"] == "processing" for job in jobs) <= 1
                for job_id, job in zip(ids, jobs):
                    state = [job["status"], job["progress"]]
                    if not transitions[job_id] or transitions[job_id][-1] != state:
                        transitions[job_id].append(state)
                if all(job["status"] in {"needs_review", "failed", "cancelled"} for job in jobs):
                    break
                await asyncio.sleep(1)
            batch_seconds = perf_counter() - started
            receipt = {"batch": batch, "jobs": jobs, "transitions": transitions, "batch_seconds": batch_seconds,
                       "server": ADDRESS}
            (DEST / "app_batch_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
            assert [job["status"] for job in jobs] == ["needs_review", "needs_review"], jobs
            assert [job["original_filename"] for job in jobs] == ["short_hair.png", "white_ribbon.png"]
            assert all(not job.get("result_url") for job in jobs)
            excluded = await client.post("/api/zip", json={"job_ids": ids})
            assert excluded.status_code == 404
            from PIL import Image

            fixture = DEST / "approved_fixture.png"
            Image.new("RGB", (16, 16), "white").save(fixture)
            approved = "v1330-approved-fixture"
            job_store.create_job(approved, {"job_id": approved, "status": "done", "output_path": str(fixture),
                                           "original_filename": "approved_fixture.jpg"})
            export = (await client.post("/api/zip", json={"job_ids": [*ids, approved]})).raise_for_status().json()
            archive = (await client.get(export["url"])).raise_for_status().content
            with ZipFile(BytesIO(archive)) as zipped:
                assert zipped.namelist() == ["approved_fixture.png"]
            (DEST / "approved_only_fixture.zip").write_bytes(archive)
            receipt["approved_only_zip"] = export
            (DEST / "app_batch_receipt.json").write_text(json.dumps(receipt, indent=2), encoding="utf-8")
    finally:
        server.should_exit = True
        await task


if __name__ == "__main__":
    asyncio.run(verify())
