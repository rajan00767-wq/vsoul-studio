import asyncio
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
from fastapi import FastAPI
from httpx import ASGITransport, AsyncClient

from api import fashn_live_delivery as delivery, uniform_submission as submission


def test_disabled_worker_fails_closed(monkeypatch, tmp_path):
    monkeypatch.delenv("VSOUL_ENABLE_FASHN_LIVE_REVIEW", raising=False)
    with pytest.raises(RuntimeError, match="disabled"):
        delivery.review_live_fashn(None, None, "white", "job", destination=tmp_path)


def test_local_weight_validation_fails_closed(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from commercial_model_admission import AdmissionError, checked_file

    with pytest.raises(AdmissionError, match="missing"):
        checked_file(tmp_path, "encoder.safetensors", "0" * 64)
    (tmp_path / "encoder.safetensors").write_bytes(b"unexpected checkpoint")
    with pytest.raises(AdmissionError, match="SHA-256"):
        checked_file(tmp_path, "encoder.safetensors", "0" * 64)


def test_uniform_contract_and_review_result(tmp_path, monkeypatch):
    jobs = {}
    store = SimpleNamespace(
        create_job=lambda job_id, job: jobs.update({job_id: job}),
        push_to_queue_priority=lambda *_: 1,
        get_job=jobs.get,
        update_job=lambda job_id, **values: jobs[job_id].update(values),
        queue_length=lambda: 0,
    )
    monkeypatch.setattr(submission, "_js", store)
    monkeypatch.setattr(submission, "UPLOADS_DIR", tmp_path)
    app = FastAPI()
    app.post("/api/uniform")(submission.uniform_swap)
    async def post():
        async with AsyncClient(transport=ASGITransport(app=app), base_url="http://testserver") as client:
            return [await client.post("/api/uniform", data=data, files={
                "person_file": ("portrait.png", b"source", "image/png"),
                "uniform_file": ("uniform.png", b"reference", "image/png"),
            }) for data in ({}, {"engine": "fashn_live_review", "bg_color": "white"})]

    responses = asyncio.run(post())
    old, live = (jobs[r.json()["job_id"]] for r in responses)
    # catvton is retired (CLAUDE.md: "Legacy / unused code"); the submission
    # contract's own Form default is qwen-image-edit (api/uniform_submission.py:23).
    assert old["metadata"]["engine"] == "qwen-image-edit"
    assert live["metadata"]["engine"] == "fashn_live_review"

    def review(person, garment, background, job_id, *, destination):
        assert person.endswith("_portrait.png") and garment.endswith("_uniform.png")
        assert background == "white" and job_id == live["job_id"]
        return destination / "preview.png", {"reasons": ["test_defect"]}

    monkeypatch.setattr(delivery, "review_live_fashn", review)
    asyncio.run(delivery.complete_live_job(live["job_id"], live, store, destination=tmp_path))
    assert live["status"] == "needs_review"
    assert live["defects"] == ["test_defect"]
    assert live["original_filename"] == "portrait.png"
    assert live["result_url"] == ""
    live["status"] = "cancelled"
    asyncio.run(delivery.complete_live_job(live["job_id"], live, store, destination=tmp_path))
    assert live["status"] == "cancelled"
