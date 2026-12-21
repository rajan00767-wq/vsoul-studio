"""Conditioning preparation for internal uniform qualification."""

from dataclasses import dataclass
import json

from PIL import Image


@dataclass(frozen=True)
class UniformEncoderLimits:
    portrait: tuple[int, int]
    garment: tuple[int, int]

    def __post_init__(self):
        for box in (self.portrait, self.garment):
            if len(box) != 2 or any(type(side) is not int or not 32 <= side <= 512 for side in box):
                raise ValueError("Encoder box sides must be integers between 32 and 512 pixels.")

    def prepare(
        self, source: Image.Image, diffusion_garment: Image.Image,
        garment_detail: Image.Image | None = None,
        identity_detail: Image.Image | None = None,
    ) -> list[Image.Image]:
        portrait = source.convert("RGB")
        garment = diffusion_garment.convert("RGB")
        portrait.thumbnail(self.portrait, Image.Resampling.LANCZOS)
        garment.thumbnail(self.garment, Image.Resampling.LANCZOS)
        images = [portrait, garment]
        if garment_detail is not None:
            detail = garment_detail.convert("RGB")
            detail.thumbnail(self.garment, Image.Resampling.LANCZOS)
            images.append(detail)
        if identity_detail is not None:
            if garment_detail is None:
                raise ValueError("Identity detail follows the full uniform and garment detail")
            identity = identity_detail.convert("RGB")
            identity.thumbnail((256, 320), Image.Resampling.LANCZOS)
            images.append(identity)
        return images


QUALIFICATION_ENCODER_LIMITS = UniformEncoderLimits((384, 512), (192, 256))


def extract_identity_detail(source: Image.Image, landmarks) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Crop complete facial geometry with margin for glasses arms and ears."""
    import numpy as np

    points = np.asarray(landmarks)
    if points.ndim != 2 or points.shape[1] != 2 or len(points) < 455 or not np.isfinite(points).all():
        raise ValueError("Identity detail requires valid dense portrait landmarks")
    left, right = sorted(points[[234, 454], 0])
    top, bottom = points[[10, 152], 1]
    w, h = right - left, bottom - top
    if min(w, h) < 48:
        raise ValueError("Identity detail face is too small")
    box = (max(0, round(left - .24 * w)), max(0, round(top - .22 * h)),
           min(source.width, round(right + .24 * w)), min(source.height, round(bottom + .06 * h)))
    if not (box[0] <= left < right <= box[2] and box[1] <= top < bottom <= box[3]):
        raise ValueError("Identity detail facial landmarks leave the source canvas")
    return source.convert("RGB").crop(box), box


def extract_uniform_detail(reference: Image.Image) -> tuple[Image.Image, dict]:
    """Find the upper centre of a garment-only product image on a plain backdrop."""
    import cv2
    import numpy as np

    image = reference.convert("RGB")
    rgb = np.asarray(image)
    height, width = rgb.shape[:2]
    if min(height, width) < 96:
        raise ValueError("Uniform reference is too small for a detail crop")
    band = max(2, min(height, width) // 50)
    corners = np.concatenate([
        rgb[:band, :band].reshape(-1, 3), rgb[:band, -band:].reshape(-1, 3),
        rgb[-band:, :band].reshape(-1, 3), rgb[-band:, -band:].reshape(-1, 3),
    ]).astype(np.float32)
    backdrop = np.median(corners, axis=0)
    if np.percentile(np.max(np.abs(corners - backdrop), axis=1), 90) > 20:
        raise ValueError("Uniform detail needs a plain, consistent product backdrop")
    distance = np.max(np.abs(rgb.astype(np.float32) - backdrop), axis=2)
    foreground = (distance >= 20).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    if count < 2:
        raise ValueError("Uniform foreground is unavailable")
    largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h, area = map(int, stats[largest])
    if area < .12 * height * width or w < 80 or h < 80:
        raise ValueError("Uniform foreground coverage is insufficient")
    garment = labels == largest
    upper = garment[y:y + max(1, round(.10 * h))]
    ys, xs = np.nonzero(upper)
    centre = float(np.median(xs)) if len(xs) else x + w / 2
    if abs(centre - (x + w / 2)) > .18 * w:
        raise ValueError("Uniform neckline location is ambiguous")
    box = (max(0, round(centre - .24 * w)), max(0, y - round(.025 * h)),
           min(width, round(centre + .24 * w)), min(height, y + round(.32 * h)))
    left, top, right, bottom = box
    support = float(garment[top:bottom, left:right].mean())
    if min(right - left, bottom - top) < 64 or support < .25:
        raise ValueError("Uniform detail crop does not contain sufficient fabric")
    return image.crop(box), {"crop_box": box, "garment_bbox": (x, y, w, h),
                             "garment_support_fraction": support}


def fit_diffusion_portrait(source, size, padding_rgb):
    """Center the complete source with the same continuous scale on both axes."""
    width, height = size
    scale = min(width / source.width, height / source.height)
    left = (width - source.width * scale) / 2
    top = (height - source.height * scale) / 2
    inverse = (1 / scale, 0, -left / scale, 0, 1 / scale, -top / scale)
    image = source.transform(size, Image.Transform.AFFINE, inverse, Image.Resampling.BICUBIC,
                             fillcolor=padding_rgb)
    return image, {
        "source_size": source.size, "canvas_size": size, "uniform_scale": scale,
        "offset_xy": (left, top), "inverse_affine": inverse, "padding_rgb": padding_rgb,
        "resampling": "Pillow affine bicubic",
    }


def fit_vae_portrait_preprocess(preprocess, portrait_slot, source, padding_rgb, diagnostics):
    """Keep the portrait uniform when Diffusers aligns the VAE canvas to its grid."""
    def prepare(image, height=None, width=None, **kwargs):
        if image is portrait_slot:
            image, geometry = fit_diffusion_portrait(source, (width, height), padding_rgb)
            if diagnostics is not None:
                image.save(diagnostics / "vae_portrait_conditioning.png")
                (diagnostics / "vae_portrait_geometry.json").write_text(
                    json.dumps(geometry, indent=2), encoding="utf-8",
                )
        return preprocess(image, height, width, **kwargs)

    return prepare
