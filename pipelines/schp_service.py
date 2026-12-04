"""Compatibility entry points for the retired SCHP checkpoint."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from integrations.schp import raise_checkpoint_unavailable

if TYPE_CHECKING:
    import numpy as np


# LIP-20: clothing vs background. Dress/cloth must never be treated as background.
CLOTHING_LABELS = {5, 6, 7, 10, 11, 12}  # upper, dress, coat, jumpsuit, scarf/tie, skirt
BACKGROUND_LABEL = 0
SOLID_LABELS = {1, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19}
HAIR_LABEL = 2


def available() -> bool:
    return False


def parse(
    image_rgb: np.ndarray,
    return_probabilities: bool = False,
    device: str | None = None,
    use_cache: bool = True,
    return_all_classes: bool = False,
) -> dict[str, Any]:
    """Report that the parsing checkpoint is unavailable."""
    raise_checkpoint_unavailable()


def fuse_with_birefnet(image_rgb: np.ndarray, alpha: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Protect SCHP interiors while retaining BiRefNet soft boundaries."""
    import numpy as np

    parsed = parse(image_rgb)
    fused = np.clip(alpha.astype(np.float32), 0.0, 1.0).copy()
    fused[parsed["solid_core"]] = np.maximum(fused[parsed["solid_core"]], 0.985)
    hair = parsed["labels"] == HAIR_LABEL
    fused[hair] = np.maximum(fused[hair], 0.88)
    fused[parsed["hair_core"]] = np.maximum(fused[parsed["hair_core"]], 0.96)
    clothing = np.isin(parsed["labels"], tuple(CLOTHING_LABELS))
    fused[clothing] = np.maximum(fused[clothing], 0.98)
    return fused, parsed["labels"]
