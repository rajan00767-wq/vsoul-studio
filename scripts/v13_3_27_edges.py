"""Bounded edge color correction for a cached, registered matte."""

import cv2
import numpy as np

from v13_3_26_delivery import normalized_alpha


def _nearest(rgb, known):
    distance, labels = cv2.distanceTransformWithLabels(
        (~known).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    colors = np.zeros((labels.max() + 1, 3), np.float32)
    colors[labels[known]] = rgb[known]
    return distance, colors[labels]


def decontaminate(rgb, matte):
    """Use nearby observed colors only. Keep the matte and opaque pixels unchanged."""
    rgb = np.asarray(rgb)
    alpha = normalized_alpha(matte)
    if rgb.dtype != np.uint8 or rgb.shape != (*alpha.shape, 3):
        raise ValueError("Expected registered RGB and alpha")
    foreground = alpha >= .995
    background = alpha <= .005
    if not foreground.any() or not background.any():
        return rgb.copy(), {"adjusted_pixels": 0}
    fd, fg = _nearest(rgb, foreground)
    bd, bg = _nearest(rgb, background)
    edge = (alpha >= .25) & (alpha <= .94) & (fd <= 5) & (bd <= 5)
    # Correct only when nearby opaque/clear RGB predicts this mixed pixel.
    w = alpha[..., None]
    residual = np.max(np.abs(rgb - (w * fg + (1 - w) * bg)), axis=2)
    contrast = np.max(np.abs(fg - bg), axis=2)
    use = edge & (residual <= 9) & (contrast >= 24)
    corrected = rgb.copy()
    bounded = np.clip(fg[use] - rgb[use].astype(np.float32), -12, 12) * .75
    corrected[use] = np.rint(rgb[use] + bounded).astype(np.uint8)
    return corrected, {"adjusted_pixels": int(np.any(corrected != rgb, axis=2).sum()),
                       "maximum_channel_delta": int(np.abs(corrected.astype(np.int16) - rgb).max())}
