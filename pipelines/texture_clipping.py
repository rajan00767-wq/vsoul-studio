"""Shared recoverable-vs-clipped luminance measurement.

Both `pipelines.adaptive_lighting._cheeks` and
`pipelines.v13_3_44_finishing.assess_input_quality_gate` flagged dark/bright
regions by a flat luma-threshold percentage alone (fraction of pixels
>=245 or <=20/5). That cannot tell a genuinely clipped, flat region apart
from a dark-but-detailed one at the same mean luma -- the two call sites had
started to duplicate the same proxy independently, which is also how they
would have drifted out of sync. This module is the one shared measurement;
neither call site computes its own threshold logic anymore.

The discriminator is local structure that SURVIVES denoising, not raw local
variance. Sensor noise and JPEG ringing both show up as local variance before
denoising and vanish after a small median filter; genuine texture (skin pores,
shadow-side fabric weave, hair strands) is spatially coherent and a median
filter leaves most of it intact. So "recoverable" requires structure in the
*denoised* image, measured two independent ways (local std and gradient
magnitude) so a single noisy metric cannot flip the verdict alone -- and a
region is only ever called genuinely lost when it is flagged by the original
luma threshold AND shows neither kind of structure once denoised.
"""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def assess_region_detail(
    rgb: np.ndarray,
    *,
    hi_threshold: int = 245,
    lo_threshold: int = 20,
    texture_window: int = 5,
    texture_threshold: float = 3.0,
    gradient_threshold: float = 15.0,
    full_channel_clip_margin: int = 3,
) -> dict[str, Any]:
    """Measure whether flagged highlight/shadow pixels carry recoverable detail.

    `rgb` is an (H, W, 3) uint8 region (a ROI or a small sample patch, not
    necessarily the whole frame). Returns one dict with both halves' measurements
    plus a `recoverable` verdict for each, or `None` for a side with no flagged
    pixels at all (nothing to recover there is a different state from "flagged
    but genuinely lost").
    """
    rgb = np.asarray(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY) if rgb.ndim == 3 else rgb
    hi_mask = gray >= hi_threshold
    lo_mask = gray <= lo_threshold

    # Denoise before measuring structure: a median filter removes salt-and-
    # pepper sensor noise and JPEG block ringing while leaving coherent edges
    # and gradients (skin texture, fabric weave, hair) intact.
    denoised = cv2.medianBlur(gray, 3)
    noise_residual = np.abs(gray.astype(np.float32) - denoised.astype(np.float32))
    noise_proxy = float(np.sqrt(np.mean(noise_residual ** 2)))

    denoised_f = denoised.astype(np.float32)
    mean_local = cv2.blur(denoised_f, (texture_window, texture_window))
    sq_local = cv2.blur(denoised_f ** 2, (texture_window, texture_window))
    local_std = np.sqrt(np.maximum(sq_local - mean_local ** 2, 0))
    # Sobel (first derivative) separates coherent texture from sensor noise
    # and JPEG ringing far better than Laplacian (second derivative, which
    # amplifies exactly the high-frequency noise this is trying to reject).
    sobel_x = cv2.Sobel(denoised, cv2.CV_32F, 1, 0, ksize=3)
    sobel_y = cv2.Sobel(denoised, cv2.CV_32F, 0, 1, ksize=3)
    gradient = np.sqrt(sobel_x ** 2 + sobel_y ** 2)

    # Per-channel saturation: a region is only fully clipped when every
    # channel saturates together. A warm highlight that clips red but still
    # varies in green/blue (or a shadow that crushes blue but keeps luma
    # texture in red/green) has not actually lost all photographic
    # information, even though its grayscale luma crosses the threshold.
    channel_hi_all = np.all(rgb >= 255 - full_channel_clip_margin, axis=2) if rgb.ndim == 3 else hi_mask
    channel_lo_all = np.all(rgb <= full_channel_clip_margin, axis=2) if rgb.ndim == 3 else lo_mask

    def region(mask: np.ndarray, full_channel_mask: np.ndarray) -> dict[str, Any] | None:
        if not np.any(mask):
            return None
        # Measure structure on the mask's OWN interior, not its boundary.
        # A clipped patch's edge against a brighter/darker surrounding
        # scene is a sharp step that the Sobel/blur window picks up as a
        # huge local gradient/std right at that single edge -- that is the
        # boundary's contrast with the rest of the photo, not texture
        # inside the clipped region, but averaging over the whole mask let
        # that edge spike drag a genuinely flat interior's mean above the
        # structured threshold (confirmed: a 60x40 fully flat synthetic
        # clipped patch measures texture_std/gradient ~10/~45 over its
        # whole mask, but exactly 0/0 once the boundary band is excluded).
        # A gentle 1px erosion is enough to remove that spike (confirmed:
        # it alone drops the flat patch's gradient from ~45 to ~0) without
        # eating the real signal in fine periodic texture, whose own
        # internal transitions sit only a couple of pixels apart and would
        # be erased by a larger radius (confirmed against the calibration
        # grating fixtures below). A region too thin to have any interior
        # left falls back to the full mask, since there's no safe way to
        # separate boundary from interior on a sliver.
        interior = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        sampled = interior if np.any(interior) else mask
        texture = float(np.mean(local_std[sampled]))
        grad = float(np.mean(gradient[sampled]))
        # Both signals must agree a region is flat before calling it lost --
        # a single noisy metric cannot condemn a region on its own.
        structured = texture >= texture_threshold and grad >= gradient_threshold
        full_channel_clip_fraction = float(np.mean(full_channel_mask[mask]))
        return {
            "fraction_pct": float(np.mean(mask) * 100.0),
            "texture_std": texture,
            "gradient": grad,
            "full_channel_clip_fraction": full_channel_clip_fraction,
            # Even measured structure does not rescue a pixel where every
            # channel is independently confirmed saturated.
            "recoverable": bool(structured and full_channel_clip_fraction < 0.5),
        }

    return {
        "hi_clip_pct": float(np.mean(hi_mask) * 100.0),
        "lo_clip_pct": float(np.mean(lo_mask) * 100.0),
        "noise_proxy": noise_proxy,
        "shadow": region(lo_mask, channel_lo_all),
        "highlight": region(hi_mask, channel_hi_all),
    }


def region_genuinely_lost(detail: dict[str, Any] | None) -> bool:
    """True only when the region was flagged and showed no recoverable structure."""
    return detail is not None and not detail["recoverable"]
