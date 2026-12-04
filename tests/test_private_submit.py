import json
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import job_store
from api import private_operator
from api.private_review import submit_private_qualification


def invoke(coroutine):
    try:
        coroutine.send(None)
    except StopIteration as done:
        return done.value
    raise AssertionError("Private submission unexpectedly suspended")


class MemoryUpload:
    def __init__(self, filename, content):
        self.filename, self.content = filename, content

    async def read(self):
        return self.content


def test_private_upload_checks_reference_background_dimensions_and_is_one_shot(tmp_path, monkeypatch):
    job_id = str(uuid4())
    permit_dir = tmp_path / job_id
    permit_dir.mkdir()
    source = permit_dir / "source.png"
    reference = permit_dir / "reference.png"
    source_bytes, reference_bytes = b"synthetic private source", b"synthetic uniform reference"
    source.write_bytes(source_bytes)
    reference.write_bytes(reference_bytes)
    (permit_dir / "authorization.json").write_text(json.dumps({
        "generation_setup": {"background_rgb": [4, 126, 246], "final_size": [600, 800],
                             "steps": 4, "cfg": 1.0}
    }))
    permit = SimpleNamespace(directory=permit_dir, source=source, reference=reference)
    monkeypatch.setattr(private_operator, "_GRANTS", tmp_path / "operator_grants")
    monkeypatch.setattr(job_store, "health_check", lambda: True)
    monkeypatch.setattr("pipelines.qwen_uniform_qualification.inspect_qualification", lambda _id: permit)
    jobs, queued = {}, []
    monkeypatch.setattr(job_store, "get_job", lambda _id, strict=False: jobs.get(_id))
    def create(_id, data, strict=False):
        assert strict is True
        jobs[_id] = dict(data)
    monkeypatch.setattr(job_store, "create_job", create)
    monkeypatch.setattr(job_store, "push_to_queue_priority",
                        lambda _id, priority, strict=False: queued.append((_id, priority, strict)) or 1)

    token = private_operator.issue_grant(job_id, {"execute"}, operator="Synthetic review operator")
    def upload(person=source_bytes, uniform=reference_bytes):
        return (MemoryUpload("nested/Student Photo.png", person),
                MemoryUpload("vest-reference.png", uniform))

    def submit(background="4,126,246", width=600, height=800):
        person, uniform = upload()
        return invoke(submit_private_qualification(job_id, person, uniform, background,
                                                   width, height, token))

    from fastapi import HTTPException
    try:
        submit(background="255,255,255")
        raise AssertionError("Invalid background setup was accepted")
    except HTTPException as exc:
        assert exc.status_code == 409
    assert not jobs and not queued

    accepted = submit()
    assert accepted["status"] == "queued"
    assert queued == [(job_id, "high", True)]
    record = jobs[job_id]
    assert record["input_path"] == str(source)
    assert record["original_filename"] == "Student Photo.png"
    assert record["metadata"] == {"type": "qwen_uniform_internal_qualification",
        "original_filename": "Student Photo.png", "uniform_path": str(reference),
        "background_rgb": "4,126,246", "width": 600, "height": 800, "steps": 4, "cfg": 1.0}
    try:
        submit()
        raise AssertionError("Replayed execute grant was accepted")
    except HTTPException as exc:
        assert exc.status_code == 403
    assert len(queued) == 1
