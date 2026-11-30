from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v13_3_24_matte import export_white
from v13_3_23_geometry import export_portrait


def test_matte_export_preserves_foreground_and_physical_dimensions(tmp_path):
    photo = tmp_path / "fixture.png"
    Image.new("RGB", (200, 240), (110, 120, 130)).save(photo)
    alpha = np.zeros((240, 200), dtype=np.float32)
    alpha[45:200, 58:142] = 1
    face = SimpleNamespace(status="observed", box=(70, 58, 60, 72),
                           landmarks=[(85, 80), (115, 80), (100, 100), (90, 110), (110, 110)])
    provider = SimpleNamespace(cv=cv2, inspect=lambda _: face, similarity=lambda *_: None)
    report = export_white(photo, photo, tmp_path, provider, lambda _: alpha)
    with Image.open(tmp_path / "white_master.png") as master:
        assert master.size == (200, 240)
        assert master.getpixel((0, 0)) == (255, 255, 255)
        assert master.getpixel((100, 100)) == (110, 120, 130)
    with Image.open(tmp_path / "passport_35x45.png") as crop:
        assert crop.size == (413, 531)
        assert abs(crop.info["dpi"][0] - 300) < .1
    with Image.open(tmp_path / "foreground_alpha.png") as matte:
        assert matte.getpixel((100, 100)) == 65535
    assert report["geometry"]["headroom_fraction"] == 45 / 240
    assert report["identity_acceptance"] == "unqualified"


def test_passport_headroom_is_background_only(tmp_path):
    rgb = np.full((737, 576, 3), 120, dtype=np.uint8)
    alpha = np.zeros((737, 576), dtype=np.float32)
    alpha[8:, 100:470] = 1
    path = tmp_path / "passport.png"
    args = (rgb, alpha, [(220, 239), (350, 235)], (147, 88, 267, 369), path)
    with pytest.raises(ValueError, match="outside"):
        export_portrait(*args)
    report = export_portrait(*args, allow_top_padding=True)
    assert report["top_background_padding_pixels"] == 58
    with Image.open(path) as image:
        assert image.size == (413, 531)
        assert image.getpixel((207, 3)) == (255, 255, 255)
    alpha[0, 200] = 1
    with pytest.raises(ValueError, match="clipped"):
        export_portrait(*args, allow_top_padding=True)
