import io

import numpy as np
import pytest
from PIL import Image

from pipelines.qwen_studio_background import (
    export_qwen_foreground,
    finish_qwen_portrait,
)


@pytest.mark.parametrize("size", [(600, 800), (413, 531)])
def test_export_preserves_matte_and_dpi(tmp_path, size):
    # A strongly colored hidden background must never bleed into the edge.
    rgba = np.full((80, 60, 4), (109, 190, 231, 0), dtype=np.uint8)
    rgba[16:72, 8:52] = (25, 40, 63, 255)
    rgba[31:37, 13:19] = (109, 190, 231, 0)
    foreground = Image.fromarray(rgba)
    path = export_qwen_foreground(foreground, tmp_path / "portrait", size, None)
    with Image.open(path) as image:
        alpha_export = np.array(image)
        assert image.size == size
        assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
    clear = alpha_export[..., 3] == 0
    opaque = alpha_export[..., 3] == 255
    assert clear.any() and opaque.any()

    for background in [(255, 255, 255), (4, 126, 246), (119, 191, 145), (230, 240, 250)]:
        path = export_qwen_foreground(foreground, tmp_path / "portrait", size, background)
        with Image.open(path) as image:
            rgb = np.asarray(image)
            assert image.mode == "RGB"
            assert image.info["dpi"] == pytest.approx((300, 300), abs=0.01)
            assert np.all(rgb[clear] == background)
            assert np.all(rgb[opaque] == alpha_export[opaque, :3])
            assert not np.any(np.all(rgb == (109, 190, 231), axis=-1))


def test_finish_uses_one_matte_and_keeps_distinct_native_artifacts(tmp_path, monkeypatch):
    from pipelines.birefnet_service import admitted_background_removal

    rgb = np.full((80, 60, 3), (230, 230, 230), dtype=np.uint8)
    rgb[10:75, 5:55] = (25, 40, 63)
    alpha = np.zeros(rgb.shape[:2], dtype=np.uint8)
    alpha[10:75, 5:55] = 255
    calls = []

    def matte(payload, *, use_schp):
        assert use_schp is False
        calls.append(np.asarray(Image.open(io.BytesIO(payload))).copy())
        output = io.BytesIO()
        Image.fromarray(np.dstack([rgb, alpha])).save(output, format="PNG")
        return output.getvalue()

    monkeypatch.setattr(admitted_background_removal, "remove_background", matte)
    decoded = Image.fromarray(rgb)
    raw = tmp_path / "job_qwen_raw.png"
    decoded.save(raw)
    path = finish_qwen_portrait(decoded, raw, (600, 800), (4, 126, 246))
    assert len(calls) == 1
    assert np.array_equal(calls[0], rgb)
    assert np.array_equal(np.asarray(Image.open(raw)), rgb)
    normalized = Image.open(tmp_path / "job_background_normalized_raw.png")
    assert normalized.size == decoded.size
    assert normalized.getpixel((0, 0)) == (4, 126, 246)
    assert normalized.getpixel((30, 30)) == (25, 40, 63)
    assert Image.open(path).size == (600, 800)


def test_wider_output_keeps_clipped_shoulders_at_the_frame_edges(tmp_path):
    rgba = np.zeros((80, 60, 4), dtype=np.uint8)
    rgba[48:, :] = (25, 40, 63, 255)
    path = export_qwen_foreground(
        Image.fromarray(rgba), tmp_path / "portrait", (600, 700), None,
    )
    with Image.open(path) as image:
        alpha = np.asarray(image)[..., 3]
        assert np.all(alpha[-1] == 255)
