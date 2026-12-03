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
    path = Path(__file__).resolve().parents[1] / "main.py"
    tree = ast.parse(path.read_text(encoding="utf-8"))
    worker = next(node for node in tree.body if isinstance(node, ast.AsyncFunctionDef)
                  and node.name == "_execute_queued_job")

    async def inline(function, *args):
        return function(*args)

    # The Windows test sandbox denies the event loop's socket-pair bootstrap.
    # Execute the synchronous preview inline while preserving the worker's await boundary.
    namespace = {
        "asyncio": SimpleNamespace(to_thread=inline), "LIVE_ONLY": False,
        "_js": SimpleNamespace(get_job=lambda _: {},
                               update_job=lambda j, **kw: records.append((j, kw))),
        "require_model_workflow_release": lambda: pytest.fail("preview entered the generation route"),
    }
    exec(compile(ast.Module(body=[worker], type_ignores=[]), str(path), "exec"), namespace)
    monkeypatch.setenv("VSOUL_ADAPTIVE_LIGHTING_ENABLED", "1")
    monkeypatch.setattr(lighting, "private_preview", lambda p, j, w: (
        previews.append((str(p), j, w)) or ("PRESERVE", "unchanged")
    ))
    for jid, kind, metadata in (
        ("advanced", "qwen_enhance", {}), ("bulk1", "orchestrator", {"batch": True}),
        ("bulk2", "orchestrator", {"batch": True}), ("auto", "orchestrator", {}),
        ("uniform", "uniform_swap", {}), ("quick", "qwen_enhance", {"mode": "offline"}),
    ):
        job = namespace["_execute_queued_job"](
            jid, {"input_path": jid, "metadata": {"type": kind, **metadata}},
        )
        with pytest.raises(StopIteration):
            job.send(None)
    assert previews == [(j, j, w) for j, w in (
        ("advanced", "advanced"), ("bulk1", "bulk"), ("bulk2", "bulk"),
        ("auto", "auto"), ("uniform", "uniform"), ("quick", "quick"),
    )]
    finals = [fields for _, fields in records if fields["status"] == "qualification_review"]
    assert len(finals) == 6 and all(not f["output_path"] and not f["result_url"] for f in finals)
