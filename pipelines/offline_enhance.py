"""Local optical portrait enhancement with admitted CPU matting artifacts."""

import json
from pathlib import Path
from threading import Lock

from PIL import ImageColor

_LOCK = Lock()
_MATTE = None


def backdrop_rgb(value: str) -> tuple[int, int, int]:
    if "," not in value:
        return ImageColor.getcolor(value, "RGB")
    channels = tuple(int(part.strip()) for part in value.split(","))
    if len(channels) != 3 or not all(0 <= channel <= 255 for channel in channels):
        raise ValueError("Background color must contain three channels between 0 and 255.")
    return channels


def render_offline_portrait(source: Path, destination: Path, background: tuple[int, int, int], scale: int) -> None:
    import cv2
    import numpy as np
    from PIL import Image, ImageOps

    from pipelines.photo_restoration import photo_restorer
    from scripts.commercial_model_admission import Artifact
    from scripts.v13_3_24_matte import LocalMatte

    global _MATTE
    with Image.open(source) as image:
        rgb = np.asarray(ImageOps.exif_transpose(image).convert("RGB"))

    with _LOCK:
        if _MATTE is None:
            evidence = Path(__file__).resolve().parents[1] / "outputs/production_acceptance/v13_3_24"
            items = json.loads((evidence / "birefnet_admission.json").read_bytes())["artifacts"]
            reviewed = {name: Artifact(**item) for name, item in items.items()}
            _MATTE = LocalMatte(evidence / "birefnet_package", reviewed, "cpu")
        alpha = _MATTE(rgb)

    if alpha.shape != rgb.shape[:2] or not np.isfinite(alpha).all() or alpha.min() < 0 or alpha.max() > 1:
        raise RuntimeError("Offline Enhance produced an invalid foreground mask.")

    alpha = cv2.GaussianBlur(alpha, (5, 5), 1.0)[..., None]
    source_bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    restored = photo_restorer.restore_colors_and_contrast(source_bgr)
    restored, _ = photo_restorer.enhance_faces_optical(restored)
    background_bgr = background[::-1]
    composite = (restored * alpha + np.asarray(background_bgr) * (1 - alpha)).clip(0, 255).astype(np.uint8)
    framed = photo_restorer.frame_passport_photo(composite, bg_color_bgr=background_bgr)
    result = Image.fromarray(cv2.cvtColor(framed, cv2.COLOR_BGR2RGB))
    if scale > 1:
        result = result.resize((result.width * scale, result.height * scale), Image.Resampling.LANCZOS)
    result.save(destination, "PNG", dpi=(300, 300))
