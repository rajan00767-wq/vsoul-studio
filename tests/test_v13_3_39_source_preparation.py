from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from school_id_source_preparation import plan
from v13_3_28_qwen import run


def test_crop_retains_full_frame_width_and_crown():
    def inspect(rgb):
        h, w = rgb.shape[:2]
        original = h == 600
        height = 220 if original else (230 if w > 410 else 200)
        return SimpleNamespace(status="observed", count=1, box=(w*.28, 70, w*.42, height),
                               landmarks=np.array(((w*.4, 140), (w*.6, 140), (w*.5, 180),
                                                   (w*.43, 211), (w*.57, 211))))

    original = Image.new("RGB", (400, 600), "#777777")
    cropped, enhanced, receipt = plan(original, SimpleNamespace(inspect=inspect))
    assert receipt["selected_crop"]
    assert receipt["selected_box"][:3] == (0, 0, original.width)
    assert cropped.height < original.height
    assert np.array_equal(cropped, enhanced)


def test_unlocked_generation_canvas_rejected_before_loading():
    import pytest
    with pytest.raises(ValueError, match="locked 512"):
        run(experiment="badge_free_resolution", resolution="a", generation_size=(560, 768))
