"""Opt-in CPU photographic finishing for registered portraits."""
from dataclasses import dataclass, replace
from time import perf_counter

import cv2
import numpy as np

from school_id_adaptive_framing import adaptive_plan
from v13_3_26_delivery import normalized_alpha
from v13_3_27_edges import _nearest


@dataclass(frozen=True)
class Enhancement:
    exposure: float = 0.
    white_balance: float = 0.
    denoise: float = 0.
    contrast: float = 0.
    sharpen: float = 0.

    def __post_init__(self):
        limits = (.22, .06, .25, .10, .20)
        if not all(0 <= value <= limit for value, limit in zip(vars(self).values(), limits)):
            raise ValueError("Enhancement parameter outside experimental bounds")


def diagnostics(rgb, face, alpha=None):
    """Two cheek sample windows anchored between eyes and mouth, not a skin mask."""
    rgb = np.asarray(rgb)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    points = np.asarray(face.landmarks)
    eyes = points[:2][np.argsort(points[:2, 0])]
    distance = float(np.linalg.norm(eyes[1] - eyes[0]))
    width = max(2, round(.12 * distance))
    height = max(2, round(.10 * distance))
    centers = eyes + (points[3:].mean(axis=0)[1] - eyes[:, 1])[:, None] * np.array([0., .54])
    mask = np.zeros(gray.shape, np.uint8)
    for center in centers:
        cv2.ellipse(mask, tuple(np.rint(center).astype(int)), (width, height), 0, 0, 360, 1, -1)
    if alpha is not None:
        mask &= (normalized_alpha(alpha) >= .98)
    selected = mask != 0
    values = gray[selected]
    if len(values) < 20:
        raise ValueError("Insufficient cheek sample")
    low, median, high = np.percentile(values, (10, 50, 90))
    residual = gray.astype(np.float32) - cv2.medianBlur(gray, 3)
    laplacian = cv2.Laplacian(gray, cv2.CV_32F)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    return {"cheek_luma_p10": float(low), "cheek_luma_median": float(median),
            "cheek_luma_p90": float(high), "cheek_contrast_p90_minus_p10": float(high-low),
            "shadow_clip_fraction": float((values <= 5).mean()),
            "highlight_clip_fraction": float((values >= 250).mean()),
            "edge_energy": float(np.std(laplacian[selected])),
            "noise_proxy_mad": float(np.median(np.abs(residual[selected]))),
            "median_saturation": float(np.median(hsv[..., 1][selected])),
            "median_cheek_rgb": np.median(rgb[selected], axis=0).tolist(),
            "sample_pixels": int(selected.sum())}


def choose_adaptive(measured):
    """Conservative pilot ranges. These are experimental triggers, not calibration."""
    luma = measured["cheek_luma_median"]
    return Enhancement(
        exposure=min(.22, (105-luma)/140) if luma < 90 else 0.,
        denoise=.15 if measured["noise_proxy_mad"] >= 3 else 0.,
        contrast=.055 if measured["cheek_contrast_p90_minus_p10"] < 17 else 0.,
        sharpen=.11 if measured["edge_energy"] < 10 and measured["noise_proxy_mad"] < 2 else 0.,
    )


def enhance(rgb, options, *, alpha=None, neutral_rgb=None):
    """With alpha, restrict all processing to well-supported foreground interiors."""
    rgb = np.asarray(rgb)
    matte = np.ones(rgb.shape[:2], bool) if alpha is None else normalized_alpha(alpha) >= .995
    safe = cv2.erode(matte.astype(np.uint8), np.ones((7, 7), np.uint8)) != 0
    work = rgb.astype(np.float32)
    timings = {}
    started = perf_counter()
    if options.white_balance and neutral_rgb is not None:
        neutral = np.asarray(neutral_rgb, dtype=np.float32)
        # Accept only independently identified, nearly neutral, unclipped samples.
        if neutral.shape != (3,) or not np.all(np.isfinite(neutral)) or not (
            45 <= neutral.min() <= neutral.max() <= 235 and np.ptp(neutral) <= 28
        ):
            raise ValueError("Unreliable neutral sample")
        gains = np.clip(neutral.mean() / neutral, 1-options.white_balance, 1+options.white_balance)
        work = np.clip(work * gains, 0, 255)
    timings["white_balance"] = perf_counter() - started
    started = perf_counter()
    if options.exposure:
        y = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
        gain = 1 + options.exposure * np.clip(1 - y/220, 0, 1)
        gain = np.minimum(gain, 255 / np.maximum(work.max(axis=-1), 1))
        work *= gain[..., None]
    timings["exposure"] = perf_counter() - started
    started = perf_counter()
    if options.denoise:
        y = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
        delta = cv2.bilateralFilter(y, 5, 8, 2) - y
        work += (options.denoise * np.clip(delta, -4, 4))[..., None]
    timings["denoise"] = perf_counter() - started
    for name, amount, sigma, deadband in (("contrast", options.contrast, 4, 2),
                                          ("sharpen", options.sharpen, .75, 3)):
        started = perf_counter()
        if amount:
            y = cv2.cvtColor(work, cv2.COLOR_RGB2GRAY)
            detail = y - cv2.GaussianBlur(y, (0, 0), sigma)
            delta = amount * np.sign(detail) * np.clip(np.abs(detail)-deadband, 0, 12)
            work += delta[..., None]
        timings[name] = perf_counter() - started
    adjusted = rgb.copy()
    adjusted[safe] = np.rint(np.clip(work[safe], 0, 255)).astype(np.uint8)
    return adjusted, timings


def edge_trial(rgb, alpha):
    """Bounded multicolor RGB decontamination on supported mixed-alpha pixels."""
    a = normalized_alpha(alpha)
    opaque, clear = a >= .995, a <= .005
    if not opaque.any() or not clear.any():
        return rgb.copy(), 0
    fd, foreground = _nearest(rgb, opaque)
    bd, background = _nearest(rgb, clear)
    weight = a[..., None]
    observed = rgb.astype(np.float32)
    mixture = foreground * weight + background * (1-weight)
    selected = ((a >= .42) & (a <= .95) & (fd <= 4) & (bd <= 4)
                & (np.max(np.abs(observed-mixture), axis=2) <= 8)
                & (np.max(np.abs(foreground-background), axis=2) >= 35))
    correction = np.clip((1-weight)*(background-foreground), -24, 24)
    out = rgb.copy()
    out[selected] = np.rint(np.clip(observed-correction, 0, 255))[selected].astype(np.uint8)
    return out, int(selected.sum())


def feasible_crop(alpha, face, source_size, profile, *, minimum_chest=.70):
    """Find a crop close to the requested preference using only landmarks and alpha."""
    original = adaptive_plan(alpha, face, source_size, profile, context_reviewed=True)
    reasons = set(original.get("reasons", ()))
    permitted = {"head_envelope_reaches_input_edge", "incompatible_headroom_or_centering"}
    if original["status"] != "framing_pass" and (not reasons or not reasons <= permitted):
        return original
    band_end = original["head_envelope"][3]
    mask = normalized_alpha(alpha) >= .35
    width = mask.shape[1]
    x, y, fw, fh = map(float, face.box)
    landmarks = np.asarray(face.landmarks, dtype=float)
    mouth = float(landmarks[3:, 1].max())
    eye_y = float(landmarks[:2, 1].mean())
    sensible = eye_y < landmarks[2, 1] < mouth < y+fh
    boundaries = [None]
    if sensible:
        boundary = min(band_end, int(np.ceil(mouth + .08 * fh)), int(y+fh))
        if boundary > mouth:
            boundaries.append(boundary)
    max_height = int(width * profile.size[1] / profile.size[0])
    first = round(fh * (1+minimum_chest))
    last = min(max_height, round(fh*(1+profile.chest)))
    proposals = []
    for h in sorted(set(range(first, last+1, 3)) | ({last} if first <= last else set())):
        for head in boundaries:
            for headroom in (profile.headroom, .05):
                local = replace(profile, chest=h/fh-1, headroom=headroom)
                plan = adaptive_plan(alpha, face, source_size, local, context_reviewed=True,
                                     reviewed_head_bottom=head)
                if plan["status"] != "framing_pass":
                    continue
                left, top, right, bottom = plan["crop_box"]
                if (mask[:band_end, :left].any() or mask[:band_end, right:].any()
                        or bottom - (y+fh) < .22*fh):
                    continue
                # Demand actual bilateral opaque support in the upper-chest band.
                row = int(min(bottom-1, y+1.15*fh))
                left_x, right_x = int(x+.12*fw), int(x+.88*fw)
                if not (left <= left_x < right_x < right and mask[row, left_x] and mask[row, right_x]):
                    continue
                score = abs((bottom-top)/fh - (1+profile.chest)) + abs(headroom-profile.headroom)
                proposals.append((score + (.02 if head else 0), plan, head))
    if not proposals:
        return {**original, "status": "review_required", "reasons": ["no_safe_joint_crop"]}
    _, best, boundary = min(proposals, key=lambda value: value[0])
    return {**best, "landmark_lower_head_boundary": boundary,
            "geometry_only": True, "accessory_review_required": True}
