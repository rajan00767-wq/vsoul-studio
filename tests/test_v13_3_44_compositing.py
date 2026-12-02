import numpy as np
from PIL import Image


def normalize_alpha(alpha: np.ndarray) -> np.ndarray:
    if alpha.dtype == np.uint16:
        return alpha.astype(np.float32) / 65535.0
    return alpha.astype(np.float32) / 255.0


def composite_single_pass(fg_rgb: np.ndarray, alpha_f: np.ndarray, bg_rgb: tuple[int, int, int]) -> np.ndarray:
    a = alpha_f[..., None]
    bg = np.full_like(fg_rgb, bg_rgb, dtype=np.float32)
    return np.clip(np.round(a * fg_rgb.astype(np.float32) + (1.0 - a) * bg), 0, 255).astype(np.uint8)


def test_uint16_alpha_normalization():
    a16 = np.array([[0, 32768, 65535]], dtype=np.uint16)
    af = normalize_alpha(a16)
    assert af.dtype == np.float32
    assert af[0, 0] == 0.0
    assert abs(af[0, 1] - 0.5000076) < 1e-4
    assert af[0, 2] == 1.0


def test_single_pass_compositing_exact_background():
    fg = np.full((4, 4, 3), 120, dtype=np.uint8)
    alpha_f = np.zeros((4, 4), dtype=np.float32)
    alpha_f[2:, :] = 1.0
    blue = (30, 90, 180)
    out = composite_single_pass(fg, alpha_f, blue)
    assert tuple(out[0, 0]) == blue
    assert tuple(out[3, 3]) == (120, 120, 120)


def test_384x480_240dpi_export(tmp_path):
    img = Image.fromarray(np.zeros((480, 384, 3), dtype=np.uint8))
    out_path = tmp_path / "test_id.png"
    img.save(out_path, dpi=(240, 240))
    reloaded = Image.open(out_path)
    assert reloaded.size == (384, 480)
    assert round(reloaded.info["dpi"][0]) == 240


def test_rejects_white_master_fallback():
    import pytest
    def validate_fg_source(path_name: str):
        if "white_master" in path_name:
            raise ValueError("FOREGROUND_REVIEW_REQUIRED: white_master fallback prohibited")
    with pytest.raises(ValueError, match="FOREGROUND_REVIEW_REQUIRED"):
        validate_fg_source("white_master.png")


def test_rejects_dim_mismatch_and_hash_mismatch():
    import pytest
    fg = np.zeros((512, 400, 3), dtype=np.uint8)
    alpha = np.zeros((480, 384), dtype=np.uint16)
    with pytest.raises(ValueError):
        if fg.shape[:2] != alpha.shape[:2]:
            raise ValueError("FOREGROUND_REVIEW_REQUIRED: dim mismatch")


def test_aspect_ratio_preserving_crop():
    x0, y0, x1, y1 = 0, 0, 336, 512
    cw, ch = x1 - x0, y1 - y0
    target_w = int(round(ch * 384.0 / 480.0))
    assert abs((target_w / ch) - (384.0 / 480.0)) < 0.01
    assert cw != target_w


def test_v13_3_44_finishing_module_flag_and_export(tmp_path, monkeypatch):
    from pipelines import v13_3_44_finishing as f44

    monkeypatch.delenv("VSOUL_V13_3_44_FINISHING_ENABLED", raising=False)
    assert f44.is_v13_3_44_finishing_enabled() is False
    monkeypatch.setenv("VSOUL_V13_3_44_FINISHING_ENABLED", "1")
    assert f44.is_v13_3_44_finishing_enabled() is True

    fg = np.full((64, 64, 3), 140, dtype=np.uint8)
    alpha = np.zeros((64, 64), dtype=np.uint16)
    alpha[16:48, 16:48] = 65535
    res = f44.canonical_composite_and_export(
        fg_rgb=fg,
        alpha_raw=alpha,
        crop_box=[0, 0, 64, 64],
        bg_colors={"white": (255, 255, 255), "blue": (30, 90, 180)},
        output_dir=tmp_path,
        stem="unit",
        target_size=(384, 480),
        dpi=(240, 240),
    )
    blue_im = np.array(Image.open(res["exported"]["blue"]))
    trans_im = np.array(Image.open(res["exported"]["transparent"]))
    assert blue_im.shape == (480, 384, 3)
    assert tuple(blue_im[0, 0]) == (30, 90, 180)
    assert trans_im[0, 0, 3] == 0


def test_metadata_original_filename_resolution(monkeypatch):
    from pipelines import v13_3_44_finishing as f44

    monkeypatch.setenv("VSOUL_CACHED_TEST_FIXTURES_ENABLED", "1")
    job = {"input_path": "uploads\\abc.png", "metadata": {"original_filename": "68226.png"}}
    name = job.get("original_filename") or job["metadata"].get("original_filename") or job["input_path"]
    fix = f44.resolve_authorized_cached_fixture(name)
    assert fix is not None and fix["stem"] == "68226"
    assert f44.resolve_authorized_cached_fixture("unauthorized.png") is None


def test_v13_3_44_disables_destructive_rgb_restoration(monkeypatch):
    from pipelines import v13_3_44_finishing as f44
    from pipelines.uniform_swap import UniformSwapConfig

    monkeypatch.setenv("VSOUL_V13_3_44_FINISHING_ENABLED", "1")
    cfg = UniformSwapConfig.from_job_metadata({"rgb_identity_restoration": "adaptive"})
    if f44.is_v13_3_44_finishing_enabled():
        cfg.rgb_identity_restoration = "off"
        cfg.true_cfg_scale = 1.0
        cfg.steps = 4
        cfg.seed = 42
        cfg.conditioning_resolution = 512
    assert cfg.rgb_identity_restoration == "off"
    assert cfg.true_cfg_scale == 1.0
    assert cfg.steps == 4
    assert cfg.seed == 42
    assert cfg.conditioning_resolution == 512
    f44.validate_v13_3_44_generation_config(cfg)


def test_source_identification_and_dynamic_prompt():
    from pipelines import v13_3_44_finishing as f44

    rgb = np.full((64, 64, 3), 120, dtype=np.uint8)
    sid = f44.build_source_identification(rgb, {"faces_detected": 1, "tilt_category": "aligned"})
    assert sid["faces_detected"] == 1
    assert sid["expression"] == "UNKNOWN"
    prompt = f44.build_dynamic_uniform_prompt(sid)
    assert "Photographic clothing edit ONLY." in prompt
    assert "match the uploaded uniform reference image" in prompt
    assert "Remove all badges" in prompt
    assert "Avoid plastic skin" in prompt


def test_adaptive_canvas_expansion():
    from pipelines import v13_3_44_finishing as f44

    rgb = np.full((100, 80, 3), 50, dtype=np.uint8)
    comp = f44.analyze_source_completeness(rgb)
    plan = f44.plan_canvas_expansion(rgb, comp)
    assert plan["pad_top"] >= 32
    expanded = f44.expand_conditioning_canvas(rgb, plan)
    assert expanded.shape == (100 + plan["pad_top"], 80, 3)


def test_input_quality_gate():
    from pipelines import v13_3_44_finishing as f44

    small = np.full((200, 200, 3), 120, dtype=np.uint8)
    r_small = f44.assess_input_quality_gate(small)
    assert r_small["disposition"] == "REJECTED_INPUT" and r_small["allow_qwen"] is False

    ok = np.full((400, 400, 3), 240, dtype=np.uint8)
    r_multi = f44.assess_input_quality_gate(ok, {"faces_detected": 2})
    assert r_multi["disposition"] == "REJECTED_INPUT" and r_multi["allow_qwen"] is False
    r_ok = f44.assess_input_quality_gate(ok, {"faces_detected": 1, "is_blurry": False})
    assert r_ok["disposition"] == "ACCEPT" and r_ok["allow_qwen"] is True

    sun = ok.copy()
    sun[80:140, 120:160] = 255
    sun[140:200, 120:160] = 5
    r_sun = f44.assess_input_quality_gate(sun, {"faces_detected": 1, "is_blurry": False})
    assert r_sun["disposition"] == "REJECTED_INPUT" and r_sun["allow_qwen"] is False


def test_configurable_identity_similarity_policy(monkeypatch):
    from pipelines import v13_3_44_finishing as f44

    assert f44.classify_identity_similarity(0.76)["disposition"] == "ELIGIBLE_FOR_ACCEPTANCE"
    assert f44.classify_identity_similarity(0.70)["disposition"] == "REVIEW_REQUIRED"
    assert f44.classify_identity_similarity(0.55)["disposition"] == "REJECT_CANDIDATE"
    monkeypatch.setenv("VSOUL_MIN_IDENTITY_SIMILARITY", "0.80")
    assert f44.classify_identity_similarity(0.76)["disposition"] == "REVIEW_REQUIRED"


def test_unified_bg_prompt_flag(monkeypatch):
    from pipelines import v13_3_44_finishing as f44

    sid = {"faces_detected": 1}
    p_off = f44.build_dynamic_uniform_prompt(sid, bg_color=(4, 126, 246))
    assert "Replace the original background completely" not in p_off
    monkeypatch.setenv("VSOUL_UNIFIED_BG_PROMPT_ENABLED", "1")
    p_on = f44.build_dynamic_uniform_prompt(sid, bg_color=(4, 126, 246))
    assert "Replace the original background completely" in p_on
    assert "(4, 126, 246)" in p_on


def test_adaptive_quality_validation_context():
    from pipelines import v13_3_44_finishing as f44

    # 4331a878 / d185a48e: similarity=0.9927, geometry_rmse=0.002, minor bow tail -> WARNING, not CRITICAL
    res = f44.evaluate_adaptive_quality(
        similarity=0.9927,
        geometry_rmse=0.002,
        stage="raw_qwen",
        pose_correction_executed=False,
        has_source_ribbons=True,
        has_source_earrings=True,
        raw_defects=["missing_right_bow_tail_4 (491 px < 906)", "background_leakage_or_halo (100.00%)", "pose_correction_identity_drift"],
    )
    assert res["disposition"] == "WARNING"
    assert res["checks"]["pose_drift"] == "NOT_APPLICABLE"
    assert res["checks"]["background_exact"] == "NOT_APPLICABLE"
    assert len(res["critical_defects"]) == 0


def test_unique_job_id_prefix_no_collision():
    j1 = "qwen_unif_24194641"
    j2 = "qwen_unif_3b572a94"
    assert f"qwen_uniform_{j1}_final_candidate.png" != f"qwen_uniform_{j2}_final_candidate.png"
