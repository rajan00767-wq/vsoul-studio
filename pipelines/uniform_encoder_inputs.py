"""Two-slot encoder input preparation for the internal portrait experiment."""

from dataclasses import dataclass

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
