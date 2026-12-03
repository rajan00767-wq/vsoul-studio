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

    def prepare(self, source: Image.Image, diffusion_garment: Image.Image) -> list[Image.Image]:
        portrait = source.convert("RGB")
        garment = diffusion_garment.convert("RGB")
        portrait.thumbnail(self.portrait, Image.Resampling.LANCZOS)
        garment.thumbnail(self.garment, Image.Resampling.LANCZOS)
        return [portrait, garment]


QUALIFICATION_ENCODER_LIMITS = UniformEncoderLimits((384, 512), (192, 256))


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
            image.save(diagnostics / "vae_portrait_conditioning.png")
            (diagnostics / "vae_portrait_geometry.json").write_text(
                json.dumps(geometry, indent=2), encoding="utf-8",
            )
        return preprocess(image, height, width, **kwargs)

    return prepare
