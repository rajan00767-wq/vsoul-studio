import json
import pathlib


def test_commercial_model_inventory_blocks_noncommercial():
    inv = json.loads(pathlib.Path("COMMERCIAL_MODEL_INVENTORY.json").read_text())
    blocked_names = {m["name"] for m in inv["blocked_models"]}
    assert any("CodeFormer" in n for n in blocked_names)
    assert any("InsightFace" in n for n in blocked_names)
    for m in inv["blocked_models"]:
        assert m["commercial_rights"] is False
        assert m["status"] in {"BLOCKED", "LICENSE_UNVERIFIED"}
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


def test_schp_loading_is_unavailable():
    import numpy as np
    import pytest
    from integrations.schp.modeling_schp import SCHPForSemanticSegmentation
    from pipelines import schp_service

    assert not schp_service.available()
    for load in (
        lambda: schp_service.parse(np.zeros((2, 2, 3), dtype=np.uint8)),
        lambda: SCHPForSemanticSegmentation.from_pretrained("unused"),
        lambda: SCHPForSemanticSegmentation.from_schp_checkpoint("unused.pth"),
    ):
        with pytest.raises(RuntimeError, match="LICENSE_UNVERIFIED"):
            load()
