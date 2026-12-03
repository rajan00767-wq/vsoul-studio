from types import SimpleNamespace

import numpy as np
from PIL import Image
import pytest

from pipelines import adaptive_lighting as lighting


def cheek(luma, **changes):
    return {"luma": luma, "spread": 12, "chroma": [12, 15], "clipped": 0,
            "noise_proxy": 1, "row_delta": 0, **changes}


@pytest.mark.parametrize(("levels", "evidence", "workflow", "decision"), [
    ((155, 159), None, "quick", "PRESERVE"),
    ((61, 65), None, "auto", "PRESERVE"),
    ((61, 65), "mild", "auto", "BOUNDED_EXPOSURE"),
    ((61, 65), "moderate", "bulk", "PROTECTED_DPRNET"),
    ((61, 65), "moderate", "quick", "BOUNDED_EXPOSURE"),
    ((92, 126), None, "uniform", "LOCALIZED_LIGHTING"),
    ((92, 126), "moderate", "uniform", "REVIEW_REQUIRED"),
    ((92, 126), "lost_detail", "advanced", "RECAPTURE_REQUIRED"),
    ((92, 126), "significant", "advanced", "QWEN_REQUIRED"),
    ((92, 126), "significant", "quick", "REVIEW_REQUIRED"),
])
def test_shared_decisions(levels, evidence, workflow, decision):
    rgb = np.zeros((360, 400, 3), np.uint8)
    face = SimpleNamespace(status="observed")
    result = lighting.assess(rgb, face, list(map(cheek, levels)),
                             workflow=workflow, exposure_evidence=evidence)
    assert result.decision == decision
    assert result.rgb is rgb and not result.applied
    assert result.measurements["white_balance_applied"] is False


def test_unreliable_samples_and_clipping_hold():
    rgb = np.zeros((360, 400, 3), np.uint8)
    face = SimpleNamespace(status="observed")
    assert lighting.assess(rgb, face, None, workflow="auto").decision == "REVIEW_REQUIRED"
    assert lighting.assess(rgb, face, [cheek(34), cheek(183, clipped=.5)],
                           workflow="auto").decision == "RECAPTURE_REQUIRED"
    assert lighting.assess(rgb, face, [cheek(93), cheek(130, row_delta=40)],
                           workflow="auto").decision == "REVIEW_REQUIRED"


def test_correction_and_rollback_preserve_input(monkeypatch):
    rgb = np.full((360, 400, 3), 70, np.uint8)
    provider = SimpleNamespace(inspect=lambda _: SimpleNamespace(status="observed", landmarks=None),
                               similarity=lambda *_: .99)
    monkeypatch.setattr(lighting, "_cheeks", lambda *_: [cheek(70), cheek(72)])
    monkeypatch.setattr(lighting, "_protected_dprnet", lambda _: pytest.fail("unnecessary DPRNet"))
    untouched = lighting.enhance(rgb, workflow="quick", provider=provider)
    assert untouched.rgb is rgb
    lifted = lighting.enhance(rgb, workflow="bulk", exposure_evidence="mild", provider=provider)
    assert lifted.applied and np.all(lifted.rgb > rgb) and np.all(rgb == 70)
    monkeypatch.setattr(provider, "similarity", lambda *_: .80)
    rejected = lighting.enhance(rgb, workflow="bulk", exposure_evidence="mild", provider=provider)
    assert rejected.decision == "REVIEW_REQUIRED" and rejected.rgb is rgb


def test_worker_dispatches_each_source_privately(monkeypatch):
    import ast
    from pathlib import Path

    records = []
    previews = []
    entered_generation = []
    released = []
    path = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    worker = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                  and node.name == "_execute_queued_job")

    async def inline(function, *args):
        return function(*args)

    # The Windows test sandbox denies the event loop's socket-pair bootstrap.
    # Execute the synchronous preview inline while preserving the worker's await boundary.
    class Dispatched(Exception):
        """Stops the worker at the generation boundary without running a model."""

    def release():
        entered_generation.append(True)
        raise Dispatched

    decisions = {}
    namespace = {
        "asyncio": SimpleNamespace(to_thread=inline), "LIVE_ONLY": False,
        "_js": SimpleNamespace(get_job=lambda _: {},
                               update_job=lambda j, **kw: records.append((j, kw)),
                               remove_from_queue=lambda _: None),
        "require_model_workflow_release": release,
        "Path": Path,
        "time": SimpleNamespace(time=lambda: 0.0),
        "logger": SimpleNamespace(exception=lambda *a, **k: None, info=lambda *a, **k: None),
        "JobCancelledError": type("JobCancelledError", (Exception,), {}),
        "_release_cuda_between_jobs": lambda _: released.append(True),
    }
    exec(compile(ast.Module(body=[worker], type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setenv("VSOUL_ADAPTIVE_LIGHTING_ENABLED", "1")
    monkeypatch.setattr(lighting, "private_preview", lambda p, j, w: (
        previews.append((str(p), j, w)) or (*decisions[j], None)
    ))

    cases = (
        ("advanced", "qwen_enhance", {}, "advanced", "PRESERVE"),
        ("bulk1", "orchestrator", {"batch": True}, "bulk", "BOUNDED_EXPOSURE"),
        ("bulk2", "orchestrator", {"batch": True}, "bulk", "REVIEW_REQUIRED"),
        ("auto", "orchestrator", {}, "auto", "RECAPTURE_REQUIRED"),
        ("uniform", "uniform_swap", {}, "uniform", "LOCALIZED_LIGHTING"),
        ("quick", "qwen_enhance", {"mode": "offline"}, "quick", "PROTECTED_DPRNET"),
    )
    decisions.update({jid: (decision, "reason") for jid, _, _, _, decision in cases})
    for jid, kind, metadata, _, decision in cases:
        job = namespace["_execute_queued_job"](
            jid, {"input_path": jid, "metadata": {"type": kind, **metadata}},
        )
        # A cleared decision must reach the generation boundary; an orchestrator
        # job is still release-blocked there, which the worker reports as failed.
        with pytest.raises(StopIteration):
            job.send(None)

    assert previews == [(jid, jid, workflow) for jid, _, _, workflow, _ in cases]
    finals = {jid: fields for jid, fields in records if fields.get("status") == "qualification_review"}
    assert set(finals) == {"bulk2", "auto", "quick"}
    assert all(not f["output_path"] and not f["result_url"] for f in finals.values())

    cleared = {jid: fields for jid, fields in records if fields.get("stage") == "lighting_cleared"}
    assert set(cleared) == {"advanced", "bulk1", "uniform"}
    assert cleared["uniform"]["lighting_decision"] == "LOCALIZED_LIGHTING"
    # Only the eligible cleared types continue into generation; `bulk1` is an
    # orchestrator job and is refused by the release block before dispatch.
    assert len(entered_generation) == 2


def test_cleared_decisions_are_disjoint_from_terminal():
    assert not lighting.TERMINAL_DECISIONS & {"PRESERVE", "BOUNDED_EXPOSURE", "LOCALIZED_LIGHTING"}
    assert "QWEN_REQUIRED" in lighting.TERMINAL_DECISIONS
