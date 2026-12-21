"""V13.3.13 §3/§4 — periodicity and texture-continuity evidence.

Two separate consumers, one shared idea.

**Accessory ownership (§3).** Configuration D leaked 653 px from the checked
shirt: one check square looks exactly like a compact blob with a crisp colour
boundary. What distinguishes it is not its own appearance but its *context* — it
is one tile of a lattice that continues across the surrounding garment. So the
cue is "does this region's pattern continue into its surroundings", NOT "does
this region contain a repeating pattern". The spec is explicit that accessories
must not be rejected merely for having repeating patterns, which is why checked
and striped bows are in the fixture set: a patterned bow's pattern STOPS at its
boundary.

**Seam detection (§4).** A striped garment produces strong full-width horizontal
edges at every stripe, so a gradient threshold cannot separate stripes from a
composite seam. But a stripe family is *periodic and in phase*; a seam is a
*phase discontinuity* — the pattern's rhythm breaks, or an isolated edge appears
where the period predicts none. That also means a genuine seam INSIDE striped
fabric is detectable, which a "repeated edges are safe" rule would miss.

No model inference; pure signal analysis, CPU-testable.
"""
from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

logger = logging.getLogger(__name__)


# ───────────────────── accessory pattern continuity (§3) ─────────────────────

def pattern_continuity(
    gray: np.ndarray, region: np.ndarray, ring_px: int = 14
) -> Dict[str, float]:
    """How much does `region`'s texture continue into the ring around it?

    Returns a dict with `continuity` in [0, 1]: high means the region is a tile
    of its surroundings (garment pattern), low means its texture stops at its
    own boundary (a distinct object).

    Compares normalized intensity-gradient histograms, which capture pattern
    structure (edge density and orientation mix) while being insensitive to the
    region's own mean colour — a patterned bow and the garment behind it can
    share a palette yet differ in structure.
    """
    region = region.astype(bool)
    if region.sum() < 40:
        return {"continuity": 0.0, "measurable": 0.0}

    k = 2 * ring_px + 1
    ring = (cv2.dilate(region.astype(np.uint8), np.ones((k, k), np.uint8)) > 0) & ~region
    if ring.sum() < 40:
        return {"continuity": 0.0, "measurable": 0.0}

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)

    def hist(mask: np.ndarray) -> np.ndarray:
        h, _ = np.histogram(mag[mask], bins=16, range=(0.0, 400.0))
        s = h.sum()
        return (h / s) if s else h.astype(np.float64)

    hr, hs = hist(region), hist(ring)
    # Histogram intersection: 1.0 = identical texture statistics.
    inter = float(np.minimum(hr, hs).sum())

    # Mean edge density also has to be comparable; a flat ornament on patterned
    # fabric can coincidentally match the histogram shape.
    dr, ds = float(mag[region].mean()), float(mag[ring].mean())
    density_ratio = min(dr, ds) / max(1e-6, max(dr, ds))

    return {
        "continuity": round(float(inter * density_ratio), 4),
        "measurable": 1.0,
        "region_edge_density": round(dr, 2),
        "ring_edge_density": round(ds, 2),
    }


def lattice_membership(
    gray: np.ndarray, region: np.ndarray, garment: np.ndarray, tol: float = 0.30
) -> Dict[str, float]:
    """Is `region` positioned on the repeating lattice of the garment's pattern?

    Estimates the garment's dominant horizontal and vertical periods by
    autocorrelation of its edge profile, then checks whether the region's centre
    sits at an integer multiple of that period from the pattern's phase. A check
    square of a checked shirt does; a bow pinned at an arbitrary spot does not.

    `membership` in [0, 1]; 0 when no period is detectable, which is the safe
    default since absence of a lattice is not evidence of anything.
    """
    region = region.astype(bool)
    garment = garment.astype(bool)
    if region.sum() < 40 or garment.sum() < 2000:
        return {"membership": 0.0, "measurable": 0.0}

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)

    ys, xs = np.where(garment)
    y0, y1 = int(ys.min()), int(ys.max())
    x0, x1 = int(xs.min()), int(xs.max())
    if y1 - y0 < 40 or x1 - x0 < 40:
        return {"membership": 0.0, "measurable": 0.0}

    gmask = garment[y0:y1 + 1, x0:x1 + 1]

    def period_of(profile: np.ndarray) -> Optional[int]:
        p = profile - profile.mean()
        if np.allclose(p, 0):
            return None
        ac = np.correlate(p, p, mode="full")[len(p) - 1:]
        if ac[0] <= 0:
            return None
        ac = ac / ac[0]
        # Select the strongest clear secondary peak, not the first one. A
        # broad check stripe can produce a smaller local peak at its width
        # (8px in the checked-garment fixture) before the actual repeat peak
        # (20px). Taking the first peak mistakes stripe width for pattern
        # period and makes a thin candidate disagree with its garment even
        # when both show the same repeated pattern.
        peaks = [
            (float(ac[lag]), lag)
            for lag in range(6, min(len(ac) - 1, 160))
            if ac[lag] > 0.35
            and ac[lag] >= ac[lag - 1]
            and ac[lag] >= ac[lag + 1]
        ]
        if not peaks:
            return None
        return max(peaks, key=lambda item: (item[0], -item[1]))[1]

    rows = np.abs(gy[y0:y1 + 1, x0:x1 + 1])
    cols = np.abs(gx[y0:y1 + 1, x0:x1 + 1])
    row_prof = np.where(gmask, rows, 0).sum(axis=1)
    col_prof = np.where(gmask, cols, 0).sum(axis=0)

    py, px = period_of(row_prof), period_of(col_prof)
    if py is None and px is None:
        return {"membership": 0.0, "measurable": 0.0, "period_y": 0, "period_x": 0}

    rys, rxs = np.where(region)
    cy, cx = float(rys.mean()) - y0, float(rxs.mean()) - x0
    rys2, rxs2 = np.where(region)
    ry0, ry1 = int(rys2.min()), int(rys2.max())
    rx0, rx1 = int(rxs2.min()), int(rxs2.max())
    region_height, region_width = ry1 - ry0 + 1, rx1 - rx0 + 1

    def phase_fit(centre: float, period: Optional[int], profile: np.ndarray) -> Optional[float]:
        if period is None or period <= 0:
            return None
        # Phase = offset of the strongest profile peak within one period.
        idx = int(np.argmax(profile[:period * 3])) % period if len(profile) >= period else 0
        frac = ((centre - idx) % period) / period
        # Distance to the nearest lattice line, in period units (0 = on-lattice).
        return float(min(frac, 1.0 - frac))

    # A short region cannot establish phase on an axis it does not span for
    # at least three repeats. Including that unsupported axis diluted a valid
    # horizontal match for the 72x15 checked-garment strip (the region has 3+
    # horizontal repeats but less than one vertical repeat).
    fits = []
    if py and region_height >= 3 * py:
        fit = phase_fit(cy, py, row_prof)
        if fit is not None:
            fits.append(fit)
    if px and region_width >= 3 * px:
        fit = phase_fit(cx, px, col_prof)
        if fit is not None:
            fits.append(fit)
    if not fits:
        return {"membership": 0.0, "measurable": 0.0,
                "period_y": py or 0, "period_x": px or 0}

    on_lattice = float(np.mean([1.0 if f <= tol else 0.0 for f in fits]))

    # V13.3.13 §5: POSITION on the lattice is not membership OF the lattice.
    # Measured on PA_04: a floral bow lying on a patterned dress sits at a
    # lattice phase by coincidence and was charged the full -1.0 penalty,
    # leaving the correctly-partitioned bow at +1.039 against a 1.2 accept
    # threshold. An object is part of the garment's pattern only if its OWN
    # interior carries that pattern's period too. Require the region to repeat
    # at the garment's period before charging it as lattice.
    region_repeats = 0.0
    if (ry1 - ry0) >= 3 * (py or 10**9) or (rx1 - rx0) >= 3 * (px or 10**9):
        rmask = region[ry0:ry1 + 1, rx0:rx1 + 1]
        r_rows = np.where(rmask, np.abs(gy[ry0:ry1 + 1, rx0:rx1 + 1]), 0).sum(axis=1)
        r_cols = np.where(rmask, np.abs(gx[ry0:ry1 + 1, rx0:rx1 + 1]), 0).sum(axis=0)
        r_py, r_px = period_of(r_rows), period_of(r_cols)
        for own, garm in ((r_py, py), (r_px, px)):
            if own and garm and abs(own - garm) <= max(2, int(0.25 * garm)):
                region_repeats = 1.0
                break

    membership = on_lattice * region_repeats
    return {
        "membership": round(membership, 4),
        "measurable": 1.0,
        "on_lattice_position": round(on_lattice, 4),
        "region_repeats_garment_period": region_repeats,
        "period_y": int(py or 0),
        "period_x": int(px or 0),
        "phase_offsets": [round(f, 4) for f in fits],
    }


# ───────────────────── seam: phase-aware detection (§4) ─────────────────────

@dataclass
class SeamDetection:
    detected: bool
    rows: List[int]
    reason: str
    diagnostics: Dict[str, object]


def detect_discontinuity(
    rgb: np.ndarray,
    gradient_threshold: float = 38.0,
    span_frac: float = 0.30,
    periodic_tolerance: float = 0.30,
) -> SeamDetection:
    """Pattern-aware horizontal discontinuity detection.

    Strong horizontal edges are collected first, exactly as the legacy gate
    does. Then, instead of raising the gradient threshold until the garment's
    own stripes fall below it (which also hid real defects at 88-99), the rows
    are tested for membership in a periodic family:

      - rows that fit a detected period, in phase, are pattern -> not a seam
      - a row that breaks the phase, or appears where the period predicts no
        edge, is a discontinuity -> seam, EVEN INSIDE striped fabric
      - with no detectable period, any qualifying row is a seam, which is the
        legacy behaviour at the legacy threshold

    Because pattern membership — not magnitude — now carries the burden of
    rejecting a garment's own stripes, the gradient threshold can go BELOW the
    legacy 45. It defaults to 38, which recovers two real defects the higher
    thresholds missed: a stacked multi-seam whose steps measure 42, and the
    low-contrast partial seam at 48 that the 95 threshold dropped entirely.
    """
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    step = np.abs(gray[2:, :].astype(float) - gray[:-2, :].astype(float))
    min_span = int(span_frac * rgb.shape[1])

    qualifying: List[Tuple[int, float]] = []
    for ry in range(step.shape[0]):
        row_s = step[ry] > 35.0
        if not np.any(row_s):
            continue
        runs = np.diff(
            np.where(np.concatenate(([row_s[0]], row_s[:-1] != row_s[1:], [True])))[0]
        )[::2]
        if len(runs) == 0 or max(runs) < min_span:
            continue
        m = float(np.mean(step[ry, row_s]))
        if m > gradient_threshold:
            qualifying.append((ry, m))

    diag: Dict[str, object] = {
        "qualifying_rows": [r for r, _ in qualifying],
        "qualifying_count": len(qualifying),
        "gradient_threshold": gradient_threshold,
    }
    if not qualifying:
        return SeamDetection(False, [], "No row exceeds the gradient threshold.", diag)

    rows = np.array([r for r, _ in qualifying])

    # Group adjacent rows into EDGES first. One stripe boundary spans 2-3 rows
    # because the step operator has a 2-row reach, and a stripe of thickness t
    # inside period p produces two edges at gaps t and p-t. Measuring the raw
    # row gaps therefore yielded an alternating 16,12 sequence whose median (14)
    # matched no actual edge, so every stripe edge looked off-phase and the
    # whole striped garment was flagged.
    edges: List[Tuple[int, float]] = []
    for r, m in qualifying:
        if edges and r - edges[-1][0] <= 3:
            # Same physical edge: keep its strongest row.
            if m > edges[-1][1]:
                edges[-1] = (edges[-1][0], m)
            continue
        edges.append((r, m))
    edge_rows = np.array([r for r, _ in edges])
    diag["edge_count"] = len(edges)
    diag["edge_rows"] = edge_rows.tolist()

    # A stripe family is periodic in its EDGE positions, allowing for the
    # two-edges-per-stripe structure: accept either a constant gap, or a
    # constant alternating pair of gaps (thickness, period - thickness).
    #
    # The period must be estimated ROBUSTLY. A single intruding seam edge shifts
    # a plain median (measured: 15 -> 13), and a period that fits nothing then
    # lets a permissive phase model absorb the intruder as just another phase.
    # Use the modal gap over the dominant family instead, so one outlier cannot
    # move it.
    period: Optional[int] = None
    if len(edge_rows) >= 4:
        gaps = np.diff(edge_rows).astype(float)
        counts: Dict[int, int] = {}
        for g in gaps:
            key = int(round(g))
            if key >= 4:
                counts[key] = counts.get(key, 0) + 1
        if counts:
            modal_gap, modal_n = max(counts.items(), key=lambda kv: kv[1])
            # Treat gaps within 1px of the mode as belonging to the family.
            fam_gaps = [g for g in gaps if abs(round(g) - modal_gap) <= 1]
            if modal_n >= 3 and len(fam_gaps) >= 0.5 * len(gaps):
                period = int(modal_gap)
            else:
                pair_sums = gaps[:-1] + gaps[1:]
                if len(pair_sums) >= 3:
                    pcounts: Dict[int, int] = {}
                    for s in pair_sums:
                        pcounts[int(round(s))] = pcounts.get(int(round(s)), 0) + 1
                    pm, pn = max(pcounts.items(), key=lambda kv: kv[1])
                    if pn >= 3 and pm >= 4:
                        period = int(pm)
    diag["detected_row_period"] = period or 0
    rows = edge_rows
    qualifying = edges

    if period is None:
        return SeamDetection(
            True, rows.tolist(),
            f"{len(rows)} qualifying row(s) with no periodic structure — "
            f"isolated discontinuity.",
            diag,
        )

    # A period exists. Flag edges that do NOT belong to the family: off the
    # predicted lattice, or markedly stronger than the family's own edges.
    #
    # Within one period a stripe contributes edges at two phases (its top and
    # its bottom), so membership is tested against the set of phases the family
    # actually occupies rather than against a single lattice line.
    mags = np.array([m for _, m in qualifying], dtype=float)
    fam_mag = float(np.median(mags))
    phase0 = int(rows[0])
    phases = np.array([(r - phase0) % period for r in rows], dtype=float)

    # The family's characteristic phases. Only phases shared by SEVERAL edges
    # count: admitting every distinct phase let a lone seam edge define its own
    # phase and so explain itself away (measured: phases [0,4,8] absorbed the
    # intruder and the seam went undetected). A genuine stripe phase recurs
    # once per period across the whole garment.
    phase_bins: Dict[int, int] = {}
    for p in phases:
        phase_bins[int(round(p / 3.0))] = phase_bins.get(int(round(p / 3.0)), 0) + 1
    min_support = max(2, int(0.15 * len(phases)))
    uniq: List[float] = [
        3.0 * b for b, n in sorted(phase_bins.items()) if n >= min_support
    ]
    diag["family_phases"] = [round(u, 1) for u in uniq]
    diag["phase_min_support"] = min_support
    if not uniq:
        return SeamDetection(
            True, rows.tolist(),
            f"Periodic period {period} px detected but no phase has consistent "
            f"support — edges are not a coherent pattern family.",
            diag,
        )

    offenders: List[int] = []
    for (r, m), p in zip(qualifying, phases):
        dist = min((min(abs(p - u), period - abs(p - u)) for u in uniq), default=period)
        off_phase = dist > 3
        much_stronger = m > fam_mag * 1.8
        if off_phase or much_stronger:
            offenders.append(int(r))

    diag["family_median_gradient"] = round(fam_mag, 2)
    diag["off_family_rows"] = offenders

    if offenders:
        return SeamDetection(
            True, offenders,
            f"Periodic pattern (period {period} px) present, but "
            f"{len(offenders)} row(s) break its phase or far exceed its edge "
            f"strength — a seam inside patterned fabric.",
            diag,
        )
    return SeamDetection(
        False, [],
        f"All {len(rows)} qualifying rows belong to one periodic family "
        f"(period {period} px) — garment pattern, not a seam.",
        diag,
    )
