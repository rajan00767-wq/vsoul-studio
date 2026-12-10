"""Regression tests for direct-generation guardrails and target badge policy."""

import numpy as np
from PIL import Image
from pathlib import Path

from pipelines.uniform_review import (
    check_full_background_uniformity,
    resolve_target_badge_instruction,
)


def test_legacy_identity_anchor_is_gated_off_by_default():
    text = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    assert 'os.environ.get("VSOUL_LEGACY_IDENTITY_ANCHOR", "0") == "1"' in text


def test_target_badge_policy_precedence():
    remove_instr, remove_review = resolve_target_badge_instruction("REMOVE")
    assert "must NOT contain any school badge" in remove_instr
    assert "even if one appears in the reference" in remove_instr
    assert remove_review is False

    preserve_instr, preserve_review = resolve_target_badge_instruction("PRESERVE")
    assert "Retain the reference school badge" in preserve_instr
    assert preserve_review is False

    unknown_instr, unknown_review = resolve_target_badge_instruction("UNKNOWN")
    assert "UNKNOWN" in unknown_instr
    assert unknown_review is True


def test_target_badge_policy_is_wired_into_qwen_prompt():
    text = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    assert "resolve_target_badge_instruction" in text
    assert "TARGET BADGE POLICY:" in text


def test_full_background_uniformity_rejects_uneven_background():
    uneven = np.full((200, 200, 3), (4, 126, 246), dtype=np.uint8)
    # Add a materially uneven diagonal/rectangular patch within <45 Euclidean distance
    uneven[:, :100] = (4, 146, 226)
    res = check_full_background_uniformity(Image.fromarray(uneven))
    assert res["uniform"] is False


def test_direct_export_is_wired_before_legacy_post_processing():
    text = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    assert 'os.environ.get("VSOUL_DIRECT_EXPORT", "1") == "1"' in text
    assert "export_direct_decoder_portrait(generated_candidate, (width, height))" in text


def test_bg_latent_lock_is_opt_in_and_wired():
    text = Path("pipelines/qwen_edit_pipeline.py").read_text(encoding="utf-8")
    assert 'os.environ.get("VSOUL_BG_LATENT_LOCK", "0") != "1"' in text
    assert "on_step_end_with_bg_lock" in text


def test_safe_bg_latent_mask_never_clips_lower_shoulders_or_clothing():
    import pytest
    from pipelines.uniform_review import build_safe_bg_latent_mask

    with pytest.raises(ValueError, match="Valid foreground matte"):
        build_safe_bg_latent_mask(None, 64, 48)
    with pytest.raises(ValueError, match="non-empty 2D mask"):
        build_safe_bg_latent_mask(np.zeros((1024, 768), dtype=np.uint8), 64, 48)

    fg = np.zeros((1024, 768), dtype=np.uint8)
    fg[200:1024, 200:568] = 255
    mask = build_safe_bg_latent_mask(fg, 64, 48)
    assert mask[int(64 * 0.48):, :].max() == 0.0
    assert mask[0, 0] > 0.5
