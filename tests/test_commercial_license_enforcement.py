import json
import pathlib


def test_commercial_model_inventory_blocks_noncommercial():
    inv = json.loads(pathlib.Path("COMMERCIAL_MODEL_INVENTORY.json").read_text())
    blocked_names = {m["name"] for m in inv["blocked_models"]}
    assert any("CodeFormer" in n for n in blocked_names)
    assert any("InsightFace" in n for n in blocked_names)
    for m in inv["blocked_models"]:
        assert m["commercial_rights"] is False
        assert m["status"] == "BLOCKED"
    for m in inv["admitted_models"]:
        assert m["commercial_rights"] is True


def test_runtime_blocks_codeformer():
    import pytest
    from pipelines.orchestrator import PipelineOrchestrator

    orch = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orch._lazy_models = {}
    with pytest.raises(RuntimeError, match="COMMERCIAL_LICENSE_BLOCKED"):
        orch._get_codeformer()


def test_runtime_blocks_insightface():
    import pytest
    from pipelines.orchestrator import PipelineOrchestrator

    orch = PipelineOrchestrator.__new__(PipelineOrchestrator)
    orch._lazy_models = {}
    with pytest.raises(RuntimeError, match="COMMERCIAL_LICENSE_BLOCKED"):
        orch._get_face_analysis()
