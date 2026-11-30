from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v13_3_24_matte import export_white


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
