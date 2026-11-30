from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from api.fashn_cached_delivery import review_cached_fashn
from v13_3_27_edges import decontaminate
from v13_3_27_pose_gate import CHECKS, prepare_for_fashn


def test_edge_change_is_bounded_and_requires_mix_evidence():
    rgb = np.full((24, 24, 3), 200, dtype=np.uint8)
    rgb[:, 12] = 120
    rgb[:, 13:] = 40
    rgb[4, 12] = [240, 5, 240]
    alpha = np.zeros((24, 24), dtype=np.uint16)
    alpha[:, :12] = 65535
    alpha[:, 12] = 32768
    before = alpha.copy()
    corrected, metrics = decontaminate(rgb, alpha)
    assert metrics["adjusted_pixels"] == 23
    assert metrics["maximum_channel_delta"] <= 9
    assert np.all(corrected[10, 12] > rgb[10, 12])
    np.testing.assert_equal(corrected[4, 12], rgb[4, 12])
    np.testing.assert_equal(corrected[alpha == 65535], rgb[alpha == 65535])
    np.testing.assert_equal(alpha, before)


def test_camera_gate_leaves_frontal_image_and_blocks_unqualified_qwen():
    image, edited = object(), object()
    calls = []

    def editor(rgb):
        calls.append(rgb)
        return edited

    assert prepare_for_fashn(image, "skip", pose_editor=editor) == (image, "skip")
    assert prepare_for_fashn(image, "pose_only_candidate", pose_editor=editor) == (None, "review_required")
    assert not calls
    config = dict(runtime_admitted=True, input_qualified=True, pose_editor=editor)
    assert prepare_for_fashn(image, "pose_only_candidate", **config,
                             independently_verify=lambda *_: {"identity": True}) == (None, "review_required")
    assert prepare_for_fashn(image, "pose_only_candidate", **config,
                             independently_verify=lambda *_: dict.fromkeys(CHECKS, True)) == (
                                 edited, "validated_pose_only")


def test_cached_worker_feature_gate_and_real_registered_pair(tmp_path, monkeypatch):
    cache = ROOT / "outputs/production_acceptance/v13_3_25"
    directory = cache / "pilot-2956c4c3ca236ec2"
    person, garment = directory / "original.png", directory / "uniform_reference.png"
    monkeypatch.delenv("VSOUL_ENABLE_FASHN_CACHED_REVIEW", raising=False)
    with pytest.raises(RuntimeError, match="disabled"):
        review_cached_fashn(person, garment, "blue", "off", cache=cache, destination=tmp_path)
    if not directory.is_dir():
        pytest.skip("Private cache is local-only")
    monkeypatch.setenv("VSOUL_ENABLE_FASHN_CACHED_REVIEW", "1")
    output, plan = review_cached_fashn(person, garment, "transparent", "job_1", cache=cache, destination=tmp_path)
    assert plan["status"] == "framing_pass"
    with Image.open(output) as image:
        assert image.mode == "RGBA"
        assert image.size == (413, 531)
    with pytest.raises(ValueError, match="No unique"):
        review_cached_fashn(garment, person, "blue", "bad", cache=cache, destination=tmp_path)
