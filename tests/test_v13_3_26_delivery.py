import hashlib
import json
from pathlib import Path
import sys

import numpy as np
from PIL import Image
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from v13_3_26_delivery import composite, framing_plan, normalized_alpha, render_passport, validate_background


def test_16_bit_alpha_and_background_specific_validation():
    rgb = np.full((20, 20, 3), (20, 50, 90), dtype=np.uint8)
    alpha = np.zeros((20, 20), dtype=np.uint16)
    alpha[8, 8:10] = [32768, 65535]
    assert normalized_alpha(alpha)[8, 9] == 1
    assert normalized_alpha(alpha)[8, 8] == pytest.approx(.5, abs=1e-5)
    assert normalized_alpha(np.array([[128]], dtype=np.uint8))[0, 0] == pytest.approx(128 / 255)
    with pytest.raises(ValueError):
        normalized_alpha(np.array([[np.nan]]))
    blue = composite(rgb, alpha, "#1234AB")
    assert blue.getpixel((0, 0)) == (18, 52, 171)
    assert blue.getpixel((9, 8)) == (20, 50, 90)
    assert validate_background(blue, alpha, "#1234ab")
    assert not validate_background(blue, alpha, "white")
    white = np.asarray(composite(rgb, alpha, "white"))
    weight = normalized_alpha(alpha)[..., None]
    np.testing.assert_array_equal(white, np.rint(rgb * weight + 255 * (1 - weight)).astype(np.uint8))


def test_transparent_png_preserves_color_and_opacity(tmp_path):
    rgb = np.full((10, 10, 3), 72, dtype=np.uint8)
    alpha = np.tile(np.linspace(0, 65535, 10, dtype=np.uint16), (10, 1))
    p = tmp_path / "transparent.png"
    composite(rgb, alpha, "transparent").save(p)
    with Image.open(p) as im:
        assert im.mode == "RGBA"
        np.testing.assert_array_equal(np.asarray(im)[..., :3], rgb)
        assert validate_background(im, alpha, "transparent")
        crop = render_passport(im, (0, -5, 10, 10), "transparent")
        assert crop.mode == "RGBA" and crop.getpixel((300, 0))[3] == 0


def test_crown_bow_and_resolution_constraints(tmp_path):
    alpha = np.zeros((600, 460), dtype=np.uint16)
    alpha[60:380, 135:300] = 65535
    alpha[37:73, 98:155] = 65535
    alpha[378:, 62:409] = 65535
    plan = framing_plan(alpha, (220, 188), 180, 1)
    assert plan["status"] == "framing_pass"
    l, t, r, b = plan["crop_box"]
    assert t < 37 and l < 98 and r > 300 and b > 378
    passport = tmp_path / "passport.png"
    render_passport(Image.new("RGB", (460, 600), "white"), plan["crop_box"]).save(passport, dpi=(300, 300))
    with Image.open(passport) as im:
        assert im.size == (413, 531) and im.info["dpi"][0] == pytest.approx(300, abs=.01)
    assert "insufficient_source_face_resolution" in framing_plan(alpha, (220, 188), 180, .5)["reasons"]
    alpha[:65, 180:200] = 65535
    assert framing_plan(alpha, (220, 188), 180, 1)["status"] == "review_required"


def test_frozen_baseline_when_evidence_is_available():
    lock = json.loads((ROOT / "V13_3_25_BASELINE_LOCK.json").read_bytes())
    base = ROOT / lock["artifact_root"]
    if not base.is_dir():
        pytest.skip("Local protected artifacts are not carried in Git")
    for name, digest in lock["files"].items():
        assert hashlib.sha256((base / name).read_bytes()).hexdigest() == digest
    package = base / "V13_3_24_FIRST_PHOTOGRAPH_EVIDENCE.zip"
    assert hashlib.sha256(package.read_bytes()).hexdigest() == lock["evidence_sha256"]
