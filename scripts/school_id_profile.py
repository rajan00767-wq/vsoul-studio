"""Validated options for the opt-in school-ID review job."""

from dataclasses import dataclass


@dataclass(frozen=True)
class SchoolIDProfile:
    width: int = 413
    height: int = 531
    dpi: int = 300
    headroom: float = .06
    chest: float = 1.0
    lighting: str = "off"

    def __post_init__(self):
        if not (all(type(value) is int for value in (self.width, self.height, self.dpi))
                and 160 <= self.width <= 1600 and 160 <= self.height <= 1600
                and .55 <= self.width / self.height <= 1.2 and 72 <= self.dpi <= 600
                and .04 <= self.headroom <= .16 and .85 <= self.chest <= 1.15):
            raise ValueError("Invalid school-ID dimensions, DPI, headroom or chest framing")
        if self.lighting not in {"off", "mild"}:
            raise ValueError("Lighting must be off or mild")
