from unittest.mock import MagicMock
import numpy as np
from PIL import Image
from pipelines.uniform_review import validate_uniform_candidate_quality
from scripts.linux_gpu_benchmark import run_a_encoder_benchmark


def test_a_encoder_benchmark_invokes_five_uncached_runs():
    mock_pipe = MagicMock()
    mock_pipe.encode_conditioning_once.return_value = {
        "backend": "native_4bit",
        "native_success": True,
        "fallback_activated": False,
        "tensor_shape": [1, 256, 3584],
    }
    runs = run_a_encoder_benchmark(mock_pipe, runs=5)
    assert len(runs) == 5
    assert mock_pipe.encode_conditioning_once.call_count == 5
    assert runs[0]["cold_or_warm"] == "cold"
    assert runs[1]["cold_or_warm"] == "warm"
    assert all(r["cache_status"] == "bypass" for r in runs)


def test_accessory_review_enforcement_blocks_auto_acceptance():
    img = Image.new("RGB", (600, 800), (4, 126, 246))
    res = validate_uniform_candidate_quality(
        img,
        img,
        target_bg_rgb=(4, 126, 246),
        target_badge_policy="REMOVE",
        require_accessory_review=True,
    )
    assert res["requires_operator_review"] is True
    assert res["accepted"] is False
